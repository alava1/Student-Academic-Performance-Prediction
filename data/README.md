# Dataset and Data Audit

## Selected dataset
**UCI Student Performance — Mathematics (`student-mat.csv`)**

- Original source: UCI Machine Learning Repository, Student Performance, DOI: https://doi.org/10.24432/C5TG7T
- Official dataset page: https://archive.ics.uci.edu/dataset/320/student
- Original creator: Paulo Cortez (2008)
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0)
- File: `raw/student-mat.csv`
- Provenance: This repository copy is a mirror of the Mathematics CSV distributed with the UCI dataset. Cite UCI and the original creator in any academic use.

## Initial audit
| Check | Finding |
|---|---:|
| Student records | 395 |
| Columns | 33 |
| Missing cells | 0 |
| Exact duplicate data rows | 0 |
| G1 observed range | 3–19 |
| G3 observed range | 0–20 |

The file contains G1 (first-period), G2 (second-period) and G3 (final) grades. G2 is excluded from model inputs because it is not available at the chosen prediction point.

## Observed G3 grade frequencies
| G3 | Records | G3 | Records |
|---:|---:|---:|---:|
| 0 | 38 | 11 | 47 |
| 4 | 1 | 12 | 31 |
| 5 | 7 | 13 | 31 |
| 6 | 15 | 14 | 27 |
| 7 | 9 | 15 | 33 |
| 8 | 32 | 16 | 16 |
| 9 | 28 | 17 | 6 |
| 10 | 56 | 18 | 12 |
| 19 | 5 | 20 | 1 |

## Project-defined performance categories
The five operational categories and their rationale are documented in `docs/grade_category_scheme.md`.

| Category | G3 range | Records |
|---|---:|---:|
| At Risk | 0–4 | 39 |
| Poor | 5–9 | 91 |
| Average | 10–12 | 134 |
| Good | 13–15 | 91 |
| Excellent | 16–20 | 40 |
| **Total** | | **395** |

The 0–4 versus 5–9 distinction is a project convention, not an official UCI grade classification. The pass threshold at 10/20 reflects the grading context described with the dataset; the five-band scheme is study-specific. These counts are observed target frequencies, not model results.

## Important limitations
The records come from two Portuguese secondary schools and should not be treated as representative of Nigerian secondary-school students. The dataset is suitable for an academic prototype and methodological demonstration; deployment in a Nigerian school would require locally collected, appropriately authorised data and local validation.

## Attribution
Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. Licensed under CC BY 4.0.
