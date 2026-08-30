# Analysis Report

## Dataset audit

- Raw dataset: 23,436 rows × 37 columns.
- 14 raw rows are exact duplicates; 14,759 rows duplicate another record once identifiers are ignored.
- Duplicated modelling records are removed before splitting, leaving 8,378 rows.
- The reproducible stratified split has 6,702 training rows and 1,676 test rows (random state 42).

## Leakage controls

Imputation, scaling, and one-hot encoding are fit only inside training pipelines. Identifiers, constants, target-derived fields, and recruitment-source metadata are excluded. This avoids fitting preprocessing on the holdout set or letting repeated profiles inflate evaluation.

## Result and interpretation

The baseline Random Forest has the highest holdout F1-score (0.9486). The tuned Random Forest has CV F1-score 0.8250 and holdout F1-score 0.9446; both figures are retained in `metrics.json`. Feature importance is associational, not causal. External validation and fairness review are needed before operational use.
