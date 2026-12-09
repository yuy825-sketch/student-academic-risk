# Decision log

## 2026-12-07, before the independent run

This record was written after reading the December 2 draft and November 10 slides, before generating any results from this implementation. Prior project results were known. It does not retrospectively timestamp the original experiment or make this a blinded confirmation.

| Decision | Choice before execution | Rationale and expected artifact |
|---|---|---|
| D1 · Population and decision | Mathematics file only. Target `G3 < 10`. A flag initiates a teacher review for possible extra support. Treat G1 and G2 as period-specific, and grade-blind runs as proxies rather than timed prospective evaluations. | Avoid mixing subjects or claiming earlier availability of cumulative inputs. Save dataset counts, source URL and hash. |
| D2 · Models and controls | 300-tree random forest. Identical stratified 75/25 splits for clean, synthetic shortcut, grade-blind, and grade-/absence-blind variants. 10 fixed seeds (0–9), plus illustrative split 42 reported separately. Generate a 90%-in-expectation copy of the outcome as a deliberately unavailable synthetic feature. Flip it in test inputs only for a fixed-model reliance check. | Distinguish prediction performance, model reliance and recovery by attribution. Save per-split predictive metrics and reliance. |
| D3 · What counts as a feature | A named raw field is a feature. Group one-hot coordinates. Rank absolute summed signed TreeSHAP values, absolute LIME coefficients on raw fields, and summed global forest impurity importance. Perturb entire corresponding blocks. | An explanation with three displayed fields should mask three fields. Save held-out ranks, shortcut position, local fit and agreement. |
| D4 · Fidelity estimand | Hold each case's full-input predicted class fixed. For k = 0, 1, 2, 3, 5, 10, all, record deletion drops and insertion probability, together with absolute insertion gap to the full input. Test learned rankings and size-matched random rankings. Primary baseline: average over 12 actual training-row donors per case. Sensitivity baseline: training means in encoded space. Use the same donor draws for every ranked method and nested masks across k. | Comparable baselines and endpoints. Independence between replaced and retained groups is still imperfect. Report deletion D10 − D3 in probability points, median and range across splits, using 2 points as a descriptive practical reference, not a formal equivalence margin. |
| D5 · Unusual conditions | Remove the school field in the two held-out-school directions. Report both prediction and explanation metrics. Repeat fidelity with and without the shortcut and show a risk-flag subgroup on pooled splits. | Model portability and explanation portability are distinct. Two schools do not identify the causal source of a transfer gap. |
| D6 · Human evidence | Use practitioner guidance for the decision workflow and the learning-analytics study for context drift. The present evidence has no measured educator decisions or educator-rated comparison. | Keep stakeholder relevance distinct from measured utility. Do not backdate documentation or manufacture interview records. |
| D7 · Scope of inference | Treat repeated holdouts as sensitivity summaries because students overlap. Compare matched methods on the same fitted model, cases and draws. Display legacy results only if clearly attributed and labeled as historical. | Avoid treating repeated performance numbers as independent replicates, or treating a random-mask comparison as an equivalence test. |

Implementation checks were specified before running: disjoint fit/test rows, training-only transform and perturbation backgrounds, complete rankings, constant target class across perturbations, random mask size matching, and exact deletion/insertion endpoint identities. Version changes, deviations and results-dependent decisions should be appended below.

## 2026-12-07, implementation and 60% checkpoint

- The local build covers 10 pooled holdouts, illustrative seed 42, and both held-out-school directions. The original project code and original pre-result record were requested but had not been received at this checkpoint.
- The first pinned NumPy build (2.2.6) completed but issued BLAS floating-point warnings on the local Mac. The replacement pin (2.3.5) completed with runtime warnings promoted to errors. All six parsed numeric tables agreed across the two runs within 2e-9. The results in the package come from the strict run. [NumPy's macOS issue record](https://github.com/numpy/numpy/issues/28687).
- The independent table verifier reproduced held-out F1 for the explained models and reconstructed the Top-3 and Top-10 aggregate values from the case-level evidence. Full evidence includes 13 split settings, 48 model evaluations and 47,488 case-level rows. The strict run took about 62 seconds after data loading on the local Mac.

## 2026-12-07, 80% report checkpoint

- The experiment now also exports each complete raw-field order. The verifier recomputes every pairwise Top-3 and Top-10 overlap from those orders. It validated 8,904 rankings, and the six earlier tables agree with the 60% evidence within 2e-9.
- The report keeps the pooled analysis separate from the illustrative split and both held-out schools. It distinguishes the deletion contrast from the insertion reconstruction gap and shows each contrast for originally flagged cases in addition to the pooled population.
- Evidence on the teacher's workflow comes from public practitioner guidance. The historical design remains unverified. The final analysis does not claim observed improvement in educator decisions.

## 2026-12-07, final package

- In Figure 2, the largest LIME deletion-length gain in a shortcut fit prompted a post-hoc examination of the stored orders. Seed 8 leaves G1 outside the Top-3 in 89 of 99 records. The contrast is described as a case of rank instability, with no new causal inference or changed endpoint.
- The report now makes the two limitations of replacement explicit: donor rows carry valid categories, while mixing fields between students may break joint dependencies. The main result tables are unchanged since the 80% release.
- The oral defense reserves five minutes for the setup and five for results and interpretation. The deck uses a six-effect range summary at presentation scale. The report retains the individual holdout markers.

## 2026-12-09, final run time

- The 62 seconds above refers to the 60% checkpoint run. The final packaged run took 38.8 seconds, as recorded in `results/metadata.json`.
- `PROTOCOL.md` keeps its original first line ("# Decision log") because `verify_results.py` checks the file's SHA-256 against `results/metadata.json`. The file is the frozen protocol.
