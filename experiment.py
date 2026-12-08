#!/usr/bin/env python3
"""Run a local audit of feature rankings for student academic-risk prediction."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
EXPECTED_SHA = "e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80"
SOURCE = "https://doi.org/10.24432/C5TG7T"
SHORTCUT = "shortcut_signal"
EXPLAINED = ("clean", "shortcut")
METHODS = ("TreeSHAP", "LIME", "Forest MDI")
BASELINES = ("donor", "encoded_mean")
N_DONORS = 12
N_LIME = 1000
N_SHAP = 64


@dataclass(frozen=True)
class Split:
    setting: str
    seed: int
    train_school: str | None = None
    test_school: str | None = None

    def indices(self, data, labels):
        rows = np.arange(len(data))
        if self.train_school is None:
            return train_test_split(rows, test_size=0.25, random_state=self.seed, stratify=labels)
        return rows[data.school == self.train_school], rows[data.school == self.test_school]


class FeatureEncoder:
    """Use one raw column in LIME and a full one-hot block in the forest."""

    def __init__(self, train, fields):
        self.fields = list(fields)
        self.levels = {}
        self.encoders = {}
        self.group_columns = []
        self.known_levels = {}
        for i, field in enumerate(self.fields):
            if not isinstance(train[field].dtype, pd.StringDtype):
                continue
            levels = sorted(train[field].unique())
            self.levels[i] = {value: j for j, value in enumerate(levels)}
            self.known_levels[i] = levels
            self.encoders[i] = OneHotEncoder(
                categories=[np.arange(len(levels))], handle_unknown="ignore", sparse_output=False
            ).fit(np.arange(len(levels)).reshape(-1, 1))

        for i in range(len(self.fields)):
            block_width = len(self.known_levels[i]) if i in self.levels else 1
            self.group_columns.extend([i] * block_width)
        self.group_columns = np.asarray(self.group_columns)

    def raw(self, data):
        columns = [
            data[field].map(self.levels[i]).fillna(-1).to_numpy(dtype=float)
            if i in self.levels else data[field].to_numpy(dtype=float)
            for i, field in enumerate(self.fields)
        ]
        return np.column_stack(columns)

    def encode(self, raw):
        blocks = [
            self.encoders[i].transform(raw[:, i:i + 1]) if i in self.levels else raw[:, i:i + 1]
            for i in range(len(self.fields))
        ]
        return np.column_stack(blocks)


def load_data(data_file):
    digest = hashlib.sha256(data_file.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA:
        raise ValueError(f"Data checksum mismatch: {digest}")
    data = pd.read_csv(data_file, sep=";").convert_dtypes()
    if data.isna().any().any() or len(data) != 395 or data.shape[1] != 33:
        raise ValueError("Unexpected source schema")
    return data, data.G3.lt(10).to_numpy(dtype=int), digest


def ordered(scores):
    return np.argsort(-scores, axis=-1, kind="stable")


def rank_explanations(model, encoder, train_raw, test_raw, train, test, seed):
    generator = np.random.default_rng(4000 + seed)
    background = train[generator.choice(len(train), size=min(N_SHAP, len(train)), replace=False)]
    explainer = shap.TreeExplainer(
        model, data=background, feature_perturbation="interventional", model_output="probability"
    )
    explanation = explainer(test)
    values = explanation.values[:, :, 1]
    np.testing.assert_allclose(
        values.sum(axis=1) + explanation.base_values[:, 1],
        model.predict_proba(test)[:, 1],
        atol=2e-7,
    )
    groups = np.eye(len(encoder.fields))[encoder.group_columns]
    shap_scores = np.abs(values @ groups)
    forest_scores = np.broadcast_to(model.feature_importances_ @ groups, shap_scores.shape)

    # Treat the synthetic binary field as categorical even though it is stored as an integer.
    categorical = {
        field: dict(enumerate(levels)) | {-1: "unseen in training"}
        for field, levels in encoder.known_levels.items()
    }
    if SHORTCUT in encoder.fields:
        categorical[encoder.fields.index(SHORTCUT)] = ["0", "1"]
    neighborhood = LimeTabularExplainer(
        train_raw, feature_names=encoder.fields,
        categorical_features=list(categorical), categorical_names=categorical,
        class_names=["not at risk", "at risk"], discretize_continuous=False,
        feature_selection="none", random_state=5000 + seed,
    )

    def predict_raw(rows):
        return model.predict_proba(encoder.encode(rows))

    lime_scores, lime_r2 = np.zeros_like(shap_scores), np.empty(len(test))
    for j, row in enumerate(test_raw):
        explanation = neighborhood.explain_instance(
            row, predict_raw, labels=(1,), num_features=len(encoder.fields), num_samples=N_LIME
        )
        for field, coefficient in explanation.local_exp[1]:
            lime_scores[j, field] = abs(coefficient)
        lime_r2[j] = explanation.score
    scores = dict(zip(METHODS, (shap_scores, lime_scores, forest_scores)))
    return {method: ordered(score) for method, score in scores.items()}, scores, lime_r2


def classification(labels, probability):
    predicted = probability.argmax(axis=1)
    p = probability[:, 1]
    return {
        "n": len(labels), "n_at_risk": int(labels.sum()), "flagged": int(predicted.sum()),
        "f1": f1_score(labels, predicted, zero_division=0),
        "auc": roc_auc_score(labels, p), "average_precision": average_precision_score(labels, p),
        "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted, zero_division=0),
    }


def compare_rankings(ranks, n_features):
    for left, right in itertools.combinations(METHODS, 2):
        rank_left, rank_right = np.argsort(ranks[left], axis=1), np.argsort(ranks[right], axis=1)
        # The orderings are complete and ties have a deterministic input-order break.
        spearman = 1 - 6 * np.square(rank_left - rank_right).sum(1) / (n_features * (n_features**2 - 1))
        for k in (3, 10):
            overlaps = [len(set(a[:k]) & set(b[:k])) / k for a, b in zip(ranks[left], ranks[right])]
            yield {"method_a": left, "method_b": right, "k": k, "overlap": np.mean(overlaps),
                   "spearman": spearman.mean()}


def mask_features(rank_order, k, n_features):
    mask = np.zeros(rank_order.shape[:-1] + (n_features,), dtype=bool)
    np.put_along_axis(mask, rank_order[..., :k], True, axis=-1)
    if not np.all(mask.sum(axis=-1) == k):
        raise ValueError("Invalid ranking or mask size")
    return mask


def evaluate_rankings(model, encoder, train, test, ranks, seed, reference_q):
    """One donor and one size-matched random ranking per case and draw."""
    n_cases, n_fields = len(test), len(encoder.fields)
    generator = np.random.default_rng(6000 + seed)
    donor_indices = generator.integers(len(train), size=(n_cases, N_DONORS))
    reference_rows = train[donor_indices]
    original = test[:, None, :]
    original_class = reference_q.argmax(axis=1)
    case_index = np.arange(n_cases)
    full = reference_q[case_index, original_class]
    ranked_draws = {
        method: np.broadcast_to(rank[:, None, :], (n_cases, N_DONORS, n_fields))
        for method, rank in ranks.items()
    }
    ranked_draws["Random"] = generator.random((n_cases, N_DONORS, n_fields)).argsort(axis=-1)

    def held_probability(rows):
        shape = rows.shape[:-1]
        probabilities = model.predict_proba(rows.reshape(-1, rows.shape[-1])).reshape(*shape, 2)
        return np.take_along_axis(probabilities, original_class[:, None, None], axis=-1).squeeze(-1)

    for baseline in BASELINES:
        donors = reference_rows if baseline == "donor" else np.broadcast_to(train.mean(axis=0), reference_rows.shape)
        p_base = held_probability(donors)
        for method, order in ranked_draws.items():
            for k in (0, 1, 2, 3, 5, 10, n_fields):
                if k == 0:
                    p_deleted, p_inserted = full[:, None], p_base
                elif k == n_fields:
                    p_deleted, p_inserted = p_base, full[:, None]
                else:
                    mask = mask_features(order, k, n_fields)[..., encoder.group_columns]
                    deleted = np.where(mask, donors, original)
                    inserted = np.where(mask, original, donors)
                    paired = held_probability(np.concatenate([deleted, inserted], axis=1))
                    p_deleted, p_inserted = np.split(paired, 2, axis=1)
                deletion = full - p_deleted.mean(axis=1)
                insertion = p_inserted.mean(axis=1)
                gap = np.abs(p_inserted - full[:, None]).mean(axis=1)
                if k == 0:
                    np.testing.assert_allclose(deletion, 0, atol=1e-12)
                    np.testing.assert_allclose(insertion, p_base.mean(axis=1), atol=1e-12)
                if k == n_fields:
                    np.testing.assert_allclose(deletion, full - p_base.mean(axis=1), atol=1e-12)
                    np.testing.assert_allclose(insertion, full, atol=1e-12)
                    np.testing.assert_allclose(gap, 0, atol=1e-12)
                yield baseline, method, k, deletion, insertion, gap, p_base.mean(axis=1), full, original_class


def audit_split(args):
    spec, data_file = args
    started = time.monotonic()
    data, labels, _ = load_data(data_file)
    train_idx, test_idx = spec.indices(data, labels)
    if np.intersect1d(train_idx, test_idx).size or len(train_idx) + len(test_idx) != len(data):
        raise ValueError("Training and test rows must partition the source")
    y_train, y_test = labels[train_idx], labels[test_idx]
    fields = [name for name in data.columns if name != "G3"]
    if spec.train_school:
        fields.remove("school")
    shortcut_rng = np.random.default_rng(2000 + spec.seed)
    data[SHORTCUT] = np.bitwise_xor(labels, shortcut_rng.random(len(labels)) < 0.10).astype(int)
    metadata = {"setting": spec.setting, "seed": spec.seed}
    output = {name: [] for name in ("prediction", "reliance", "ranking", "orders", "agreement", "fidelity", "cases")}
    variants = {
        "clean": fields,
        "shortcut": fields + [SHORTCUT],
        "grade_blind": [name for name in fields if name not in ("G1", "G2")],
        "grade_absence_blind": [name for name in fields if name not in ("G1", "G2", "absences")],
    }
    if spec.train_school is not None:
        variants = {name: variants[name] for name in EXPLAINED}
    stages = dict(zip(("fit_rows", "test_rows"), (len(train_idx), len(test_idx))))

    with threadpool_limits(limits=1):
        for variant, selected_fields in variants.items():
            identifiers = {**metadata, "variant": variant}
            encoder = FeatureEncoder(data.iloc[train_idx], selected_fields)
            train_raw, test_raw = [encoder.raw(data.iloc[part]) for part in (train_idx, test_idx)]
            train, test = encoder.encode(train_raw), encoder.encode(test_raw)
            model = RandomForestClassifier(n_estimators=300, random_state=spec.seed, n_jobs=1)
            model.fit(train, y_train)
            np.testing.assert_array_equal(model.classes_, [0, 1])
            q = model.predict_proba(test)
            output["prediction"].append({**identifiers, **stages, **classification(y_test, q)})
            if variant == "shortcut":
                flipped = test_raw.copy()
                flipped[:, selected_fields.index(SHORTCUT)] = 1 - flipped[:, selected_fields.index(SHORTCUT)]
                q_flipped = model.predict_proba(encoder.encode(flipped))
                output["reliance"].append({
                    **identifiers, "observed_test_agreement": float(np.mean(test_raw[:, -1] == y_test)),
                    "flip_rate": float(np.mean(q.argmax(axis=1) != q_flipped.argmax(axis=1))),
                    "mean_abs_change_risk_probability": float(np.abs(q[:, 1] - q_flipped[:, 1]).mean()),
                })
            if variant not in EXPLAINED:
                continue

            ranks, scores, lime_r2 = rank_explanations(model, encoder, train_raw, test_raw, train, test, spec.seed)
            n_fields = len(selected_fields)
            for method, rank in ranks.items():
                np.testing.assert_array_equal(np.sort(rank, axis=1), np.broadcast_to(np.arange(n_fields), rank.shape))
                entry = {**identifiers, "method": method, "n_fields": n_fields,
                         "mean_lime_r2": lime_r2.mean() if method == "LIME" else None,
                         "top3_mass": np.divide(
                             np.take_along_axis(scores[method], rank[:, :3], axis=1).sum(1),
                             scores[method].sum(1)
                         ).mean()}
                if SHORTCUT in selected_fields:
                    position = np.argmax(rank == selected_fields.index(SHORTCUT), axis=1) + 1
                    entry.update(shortcut_top3=np.mean(position <= 3), shortcut_median_rank=np.median(position))
                output["ranking"].append(entry)
                for source_row, score_order in zip(test_idx, rank):
                    output["orders"].append({
                        **identifiers, "method": method, "row": int(source_row),
                        "ranked_fields": "|".join(selected_fields[index] for index in score_order),
                    })
            output["agreement"].extend(
                {**identifiers, **row} for row in compare_rankings(ranks, n_fields)
            )

            for baseline, method, k, deletion, insertion, gap, base, full, cls in evaluate_rankings(
                model, encoder, train, test, ranks, spec.seed, q
            ):
                key = {**identifiers, "baseline": baseline, "method": method, "k": k}
                for subgroup, include in (("all", np.ones(len(test), dtype=bool)), ("flagged", cls == 1)):
                    entry = {"deletion": deletion, "insertion": insertion,
                             "insertion_abs_gap": gap, "baseline_probability": base, "full_probability": full}
                    output["fidelity"].append({
                        **key, "subgroup": subgroup, "n": int(include.sum()),
                        **{name: values[include].mean() if include.any() else np.nan for name, values in entry.items()},
                    })
                if k in (3, 10):
                    for j, row in enumerate(test_idx):
                        output["cases"].append({
                            **key, "row": int(row), "true_risk": y_test[j], "flagged": cls[j],
                            "deletion": deletion[j], "insertion": insertion[j], "insertion_abs_gap": gap[j],
                        })
    print(f"{spec.setting:>12} {spec.seed:2} complete in {time.monotonic() - started:.1f}s", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=ROOT / "data/student-mat.csv", type=Path)
    parser.add_argument("--out", default=ROOT / "results", type=Path)
    parser.add_argument("--workers", default=min(4, os.cpu_count() or 1), type=int)
    parser.add_argument("--smoke", action="store_true", help="Exercise both model variants on pooled split 0")
    options = parser.parse_args()
    if not 1 <= options.workers <= (os.cpu_count() or 1):
        parser.error("--workers must be within the available CPU count")

    data, labels, digest = load_data(options.data)
    splits = [Split("pooled", seed) for seed in range(10)]
    splits += [Split("example", 42), Split("GP_to_MS", 42, "GP", "MS"), Split("MS_to_GP", 42, "MS", "GP")]
    if options.smoke:
        splits = splits[:1]
    tasks = [(split, options.data) for split in splits]
    started = time.monotonic()
    if options.workers == 1 or len(tasks) == 1:
        outputs = [audit_split(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(options.workers, len(tasks))) as pool:
            outputs = list(pool.map(audit_split, tasks))
    options.out.mkdir(parents=True, exist_ok=True)
    for name in outputs[0]:
        frame = pd.DataFrame(row for output in outputs for row in output[name])
        compressed = name in ("cases", "orders")
        path = options.out / (f"{name}.csv.gz" if compressed else f"{name}.csv")
        compression = {"method": "gzip", "mtime": 0} if compressed else None
        frame.to_csv(path, index=False, float_format="%.10g", compression=compression)
    metadata = {
        "data_url": SOURCE, "sha256": digest, "n": len(data), "n_at_risk": int(labels.sum()),
        "school_counts": data.school.value_counts().to_dict(),
        "school_at_risk": data.assign(at_risk=labels).groupby("school").at_risk.sum().to_dict(),
        "corr_G1_G2": float(data.G1.corr(data.G2)),
        "versions": {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "shap", "lime"]},
        "python": platform.python_version(), "platform": platform.platform(),
        "splits": [vars(split) for split in splits], "elapsed_seconds": round(time.monotonic() - started, 2),
        "donor_draws": N_DONORS, "lime_samples": N_LIME, "shap_background_limit": N_SHAP,
        "protocol_sha256": hashlib.sha256((ROOT / "PROTOCOL.md").read_bytes()).hexdigest(),
    }
    (options.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Complete in {metadata['elapsed_seconds']:.1f}s; wrote tables to {options.out}", flush=True)


if __name__ == "__main__":
    main()
