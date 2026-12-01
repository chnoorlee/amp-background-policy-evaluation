# E-value sensitivity

All 85,151 permissive archived edge rows were reproduced.
E-value filtering uses the E-values reported by the repeated MMseqs search; identity and coverage are unchanged.
All outer and inner folds passed class-presence checks; all qualifying edges remained inside outer folds.
Covariate baseline seed APs reproduce the archived sequence40 results exactly.
ESM baseline and both stricter-threshold reruns use the pinned regenerated vectors, with no historical vector reuse.
Model selection retains the original three C values, five outer folds, three inner folds, and three seeds.

40% identity component inventory:
- E <= 1e+06: 3480 components; largest 898 / 7923 sequences.
- E <= 1000: 3536 components; largest 799 / 7923 sequences.
- E <= 1: 3720 components; largest 227 / 7923 sequences.
- E <= 0.001: 3995 components; largest 155 / 7923 sequences.

Mean out-of-fold AP (unmatched / fully matched):
- E <= 0.001, ESM_LR: 0.977412 / 0.892666; difference -0.084746.
- E <= 0.001, covariates_LR: 0.832417 / 0.486522; difference -0.345895.
- E <= 1, ESM_LR: 0.977634 / 0.884003; difference -0.093631.
- E <= 1, covariates_LR: 0.832906 / 0.474256; difference -0.358650.
- E <= 1000, covariates_LR: 0.818424 / 0.425772; difference -0.392653.
- E <= 1e+06, ESM_LR: 0.977806 / 0.881970; difference -0.095836.
- E <= 1e+06, covariates_LR: 0.818591 / 0.421727; difference -0.396864.

Changes in component size and fold prevalence mean that numerical results are sensitive to graph specification.
A stricter significance filter can also miss weak short-peptide relationships; these thresholds do not establish a unique true homology graph.
