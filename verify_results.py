#!/usr/bin/env python3
"""Independently validate the shape, lineage and aggregation of the result files."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent
FOLD = ["setting", "seed", "variant"]
SUMMARY = FOLD + ["baseline", "method", "k"]
VALUES = ["deletion", "insertion", "insertion_abs_gap"]
TOL = 2e-9


def verify(results, smoke):
    metadata = json.loads((results / "metadata.json").read_text())
    source_digest = hashlib.sha256((ROOT / "data/student-mat.csv").read_bytes()).hexdigest()
    protocol_digest = hashlib.sha256((ROOT / "PROTOCOL.md").read_bytes()).hexdigest()
    assert metadata["sha256"] == source_digest
    assert metadata["protocol_sha256"] == protocol_digest
    assert metadata["n"] == 395 and metadata["n_at_risk"] == 130

    prediction = pd.read_csv(results / "prediction.csv")
    reliance = pd.read_csv(results / "reliance.csv")
    rank = pd.read_csv(results / "ranking.csv")
    agreement = pd.read_csv(results / "agreement.csv")
    fidelity = pd.read_csv(results / "fidelity.csv")
    cases = pd.read_csv(results / "cases.csv.gz")
    expected_folds = {("pooled", seed) for seed in range(10)}
    expected_folds |= {("example", 42), ("GP_to_MS", 42), ("MS_to_GP", 42)}
    if smoke:
        expected_folds = {("pooled", 0)}
    assert expected_folds == set(prediction[["setting", "seed"]].itertuples(index=False, name=None))
    assert len(prediction) == (4 if smoke else 48)
    assert not prediction.duplicated(FOLD).any()
    assert (prediction.fit_rows + prediction.test_rows == metadata["n"]).all()
    assert (prediction.n == prediction.test_rows).all()
    assert prediction[["f1", "auc", "average_precision", "precision", "recall"]].ge(0).all().all()
    assert prediction[["f1", "auc", "average_precision", "precision", "recall"]].le(1).all().all()
    for key, rows in prediction.groupby(["setting", "seed"], sort=False):
        assert len(rows) == (2 if "_to_" in key[0] else 4)
        assert rows[["n", "n_at_risk"]].nunique().eq(1).all()

    folds = len(expected_folds)
    assert len(reliance) == folds
    assert len(rank) == folds * 2 * 3
    assert len(agreement) == folds * 2 * 3 * 2
    assert len(fidelity) == folds * 2 * 2 * 4 * 7 * 2
    assert not fidelity.duplicated(SUMMARY + ["subgroup"]).any()
    assert not cases.duplicated(SUMMARY + ["row"]).any()
    assert np.isfinite(fidelity[VALUES].to_numpy()).all()
    assert np.isfinite(rank.top3_mass.to_numpy()).all()
    assert np.isfinite(rank.loc[rank.method == "LIME", "mean_lime_r2"].to_numpy()).all()
    assert rank.loc[rank.variant == "shortcut", "shortcut_top3"].between(0, 1).all()
    assert agreement.overlap.between(0, 1).all()
    assert agreement.spearman.between(-1, 1).all()

    # Independently recompute the saved Top-3 and Top-10 aggregates from case-level evidence.
    for subgroup, observations in (("all", cases), ("flagged", cases[cases.flagged == 1])):
        computed = observations.groupby(SUMMARY, sort=True)[VALUES].mean()
        saved = fidelity[fidelity.k.isin([3, 10]) & (fidelity.subgroup == subgroup)]
        saved = saved.set_index(SUMMARY).sort_index()
        pd.testing.assert_index_equal(computed.index, saved.index)
        np.testing.assert_allclose(computed, saved[VALUES], rtol=0, atol=TOL)
        np.testing.assert_array_equal(observations.groupby(SUMMARY).size().sort_index(), saved.n)
    anchors = cases[(cases.baseline == "donor") & (cases.method == "TreeSHAP") & (cases.k == 3)]
    reconstructed = []
    for fold, rows in anchors.groupby(FOLD):
        key = dict(zip(FOLD, fold))
        reconstructed.append({**key, "f1_check": f1_score(rows.true_risk, rows.flagged)})
    merged = pd.DataFrame(reconstructed).merge(prediction, on=FOLD, validate="one_to_one")
    np.testing.assert_allclose(merged.f1, merged.f1_check, rtol=0, atol=TOL)

    orders = pd.read_csv(results / "orders.csv.gz")
    assert not orders.duplicated(FOLD + ["method", "row"]).any()
    assert len(orders) == len(anchors) * 3
    split_orders = orders.ranked_fields.str.split("|")
    assert split_orders.map(len).isin([31, 32, 33]).all()
    assert (split_orders.map(len) == split_orders.map(lambda fields: len(set(fields)))).all()
    orders = orders.assign(fields=split_orders)
    for fold, observed in orders.groupby(FOLD):
        rankings = observed.pivot(index="row", columns="method", values="fields")
        assert not rankings.isna().any().any()
        fold_agreement = agreement.loc[(agreement[FOLD] == fold).all(axis=1)]
        for row in fold_agreement.itertuples(index=False):
            left, right = rankings[row.method_a], rankings[row.method_b]
            overlap = np.mean([len(set(a[:row.k]) & set(b[:row.k])) / row.k for a, b in zip(left, right)])
            np.testing.assert_allclose(overlap, row.overlap, rtol=0, atol=TOL)
    print(f"PASS: {len(orders):,} individual field orders and their overlap summaries")

    zero = fidelity[fidelity.k == 0]
    np.testing.assert_allclose(zero.deletion, 0, rtol=0, atol=TOL)
    np.testing.assert_allclose(zero.insertion, zero.baseline_probability, rtol=0, atol=TOL)
    complete = fidelity[fidelity.k > 10]
    np.testing.assert_allclose(complete.deletion, complete.full_probability - complete.baseline_probability, rtol=0, atol=TOL)
    np.testing.assert_allclose(complete.insertion, complete.full_probability, rtol=0, atol=TOL)
    np.testing.assert_allclose(complete.insertion_abs_gap, 0, rtol=0, atol=TOL)
    print(f"PASS: {folds} split settings, {len(prediction)} model runs, {len(cases):,} case-level results")


def compare_replay(results, reference):
    for file in ("prediction.csv", "reliance.csv", "ranking.csv", "agreement.csv", "fidelity.csv", "cases.csv.gz"):
        current, previous = (pd.read_csv(folder / file) for folder in (results, reference))
        pd.testing.assert_frame_equal(current, previous, check_exact=False, atol=TOL, rtol=0)
    if (reference / "orders.csv.gz").exists():
        pd.testing.assert_frame_equal(
            pd.read_csv(results / "orders.csv.gz"), pd.read_csv(reference / "orders.csv.gz")
        )
    print("PASS: shared result tables agree with the reference replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=ROOT / "results", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--smoke", action="store_true")
    options = parser.parse_args()
    verify(options.out, options.smoke)
    if options.reference is not None:
        compare_replay(options.out, options.reference)


if __name__ == "__main__":
    main()
