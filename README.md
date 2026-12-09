# Three features, or ten?

### Explainable AI for student academic-risk prediction · Final technical package

This is a local, independent reimplementation of the study described in Yue Yu's draft and progress talk. It uses the UCI mathematics data and produces a new set of audited numerical results. Differences in preprocessing, seeded draws and grouped attributions prevent a claim of exact reproduction of the original scripts.

## Run the experiment

Python 3.12 on macOS ARM64 was used for the packaged experiment. The experiment is CPU-only. Installation needs packages from PyPI. Once installed, the included data allow offline execution.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -W error::RuntimeWarning experiment.py --out rerun
python verify_results.py --out rerun --reference results
```

Use `--workers 1` for a serial run or `--smoke --out smoke` for a single pooled split. Verify a smoke run with `python verify_results.py --smoke --out smoke`. Tables use stable ordering and 10 significant digits. The verifier checks structural invariants and uses an absolute tolerance of 2e-9 for comparisons within the tested environment. Across operating systems or BLAS builds, LIME tie-breaks and downstream top-k masks may differ. The supplied evidence identifies its environment in `metadata.json`.

## Find the evidence

| File | Contents |
|---|---|
| `PROTOCOL.md` | Protocol frozen before the independent run, after reviewing legacy findings |
| `DECISION_LOG.md` | Decisions and execution notes |
| `results/metadata.json` | Source digest, split settings, software versions and runtime |
| `results/prediction.csv` | At-risk precision, recall, F1, ROC-AUC, and average precision by fitted model |
| `results/reliance.csv` | Test-label concordance and change in predictions after flipping only the shortcut |
| `REPORT.pdf` | Six-page conference-style technical report |
| `DEFENSE-SLIDES.pdf` | Eight slides for the ten-minute oral defense |
| `DEFENSE-GUIDE.pdf` | Two timed speaking blocks and rehearsal questions |
| `results/orders.csv.gz` | Complete ordered raw fields per held-out case and method |
| `results/ranking.csv` | Shortcut recovery, grouped attribution mass and LIME local fit |
| `results/agreement.csv` | Held-out top-k overlap and complete rank correlation |
| `results/fidelity.csv` | Deletion, insertion, insertion gap and endpoints by split, method, rank count and baseline |
| `results/cases.csv.gz` | Row-level Top-3 and Top-10 results for aggregate reconstruction |
| `data/NOTICE.md` | Attribution, license, and SHA-256 for the source mathematics file |

Pooled seeds 0–9 are the main repeated holdouts. Seed 42 is listed separately as an example. The two school-transfer runs use disjoint schools. The flagged subgroup uses the original model's predicted class. Row numbers in the case file are zero-based source indices, and rows can recur across repeated holdouts.

## Rebuild the report

```sh
python paper/assets.py
(cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex defense.tex defense-guide.tex)
```

Both figures use the ten pooled holdouts. Each point represents one split. Large markers show the arithmetic mean. The plots show split variation and use no inferential interval or hypothesis test.

- Figure 1A uses `prediction.csv:f1` within each variant. Figure 1B uses `ranking.csv:shortcut_top3` for the shortcut variant, one estimate per method and split.
- Figure 2A uses the per-split difference `deletion[k=10] - deletion[k=3]` in the all-case training-row donor results. Panel B uses `insertion_abs_gap[k=3] - insertion_abs_gap[k=10]`. The two-point guide in panel A is descriptive. The size-matched random results are tabulated in `results/fidelity.csv` and discussed in the report.
- The transfer table joins model-specific F1 from `prediction.csv` with clean TreeSHAP Top-3 donor scores in `fidelity.csv` at matched settings. `paper/values.tex` is generated from the same tables.
- Vector PDFs and high-resolution PNGs are included in `paper/figures`.

## Local Git repository

The distributed archive includes a self-contained Git bundle with the 60%, 80%, and final checkpoints. To import its history without contacting a hosting service:

```sh
git clone repository/DSCI498.bundle dsci498-research
git -C dsci498-research tag --list
```

The unpacked source can also be run directly from this directory.
