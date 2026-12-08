# Three features, or ten?

### Explainable AI for student academic-risk prediction · Experimental checkpoint

This is a local, independent reimplementation of the study described in Yue Yu's draft and progress talk. It uses the UCI mathematics data and produces a new set of audited numerical results. Differences in preprocessing, seeded draws and grouped attributions prevent a claim of exact reproduction of the original scripts.

## Run the experiment

Python 3.12 on macOS ARM64 was used for this checkpoint. The experiment is CPU-only. Installation needs packages from PyPI. Once installed, the included data allow offline execution.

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
| `results/ranking.csv` | Shortcut recovery, grouped attribution mass and LIME local fit |
| `results/agreement.csv` | Held-out top-k overlap and complete rank correlation |
| `results/fidelity.csv` | Deletion, insertion, insertion gap and endpoints by split, method, rank count and baseline |
| `results/cases.csv.gz` | Row-level Top-3 and Top-10 results for aggregate reconstruction |
| `data/NOTICE.md` | Attribution, license, and SHA-256 for the source mathematics file |

Pooled seeds 0–9 are the main repeated holdouts. Seed 42 is listed separately as an example. The two school-transfer runs use disjoint schools. The flagged subgroup uses the original model's predicted class. Row numbers in the case file are zero-based source indices, and rows can recur across repeated holdouts.
