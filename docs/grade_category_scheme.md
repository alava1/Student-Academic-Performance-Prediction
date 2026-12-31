# Final Mathematics Performance Category Scheme

## Purpose
This project converts the UCI Mathematics final grade (G3), recorded on a 0–20 scale, into five ordered categories for the classification experiment.

## Operational category boundaries

| G3 score | Category | Interpretation |
|---:|---|---|
| 0–4 | At Risk | Very low final result; priority for supportive follow-up |
| 5–9 | Poor | Below the dataset's pass threshold |
| 10–12 | Average | Pass-level result |
| 13–15 | Good | Above the basic pass range |
| 16–20 | Excellent | High achievement |

These are **project-defined operational bands**, not official UCI labels and not a claim that the original schools used these exact five categories. The UCI dataset records grades from 0 to 20; a grade of 10 is commonly treated as the pass threshold in the dataset's Portuguese grading context. The finer divisions above are adopted to operationalise the five categories required by this project. They must be described as a study-specific classification scheme in the report.

## Why this scheme is used
- It preserves the key distinction between below-pass and pass-level final outcomes at 10/20.
- It distinguishes the very lowest results (0–4) for an "At Risk" support flag from other below-pass results (5–9).
- It creates five ordered classes with a reasonably interpretable progression.
- It is simple, reproducible and defined before model training.

The split between 0–4 and 5–9 is a project convention, not an externally validated risk threshold. "At Risk" is an academic support indicator only; it must not be used to stigmatise students or make high-stakes decisions.

## Observed class counts in the audited Mathematics dataset

Based on the 395 rows in `data/raw/student-mat.csv`:

| Category | G3 range | Records |
|---|---:|---:|
| At Risk | 0–4 | 39 |
| Poor | 5–9 | 91 |
| Average | 10–12 | 134 |
| Good | 13–15 | 91 |
| Excellent | 16–20 | 40 |
| **Total** | | **395** |

These are target-label frequencies, not model predictions or evaluation results. The two smallest classes have 39 and 40 records, so evaluation must report per-class results and macro-averaged metrics. Use a stratified split where feasible, and do not claim reliable generalisation from this small dataset alone.

## Implementation rule
The target is created from G3 only:
- 0–4 → `At Risk`
- 5–9 → `Poor`
- 10–12 → `Average`
- 13–15 → `Good`
- 16–20 → `Excellent`

G3 must never be included as a predictor. G2 is also excluded from the feature set because the intended prediction point is after the first-period examination. G1 and only other predictors available at that point may be used.

## Limitations
The dataset comes from two Portuguese secondary schools. These category boundaries and any model trained on this data are suitable for a documented academic prototype, not direct grading or deployment in Nigerian schools without review and local validation.
