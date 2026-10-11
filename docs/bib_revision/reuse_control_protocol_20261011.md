# Background reuse diagnostic, frozen before its model fits

2026-10-11. Post-hoc diagnostic motivated by the already observed stability
contrast. This is not a preregistration of the original study.

Use the original 1,769 common positives and all 35,861 eligible background
sequences. Preserve the archived unmatched and fully matched constructions for
seeds 1042–1051. Sort the union of the 5,481 fully matched background identities;
for each of three mapping seeds (21011, 21012, 21013), uniformly permute the
eligible background pool and map the first 5,481 identities one-to-one onto those
columns. Carry the entire ten-construction incidence pattern through this map.
Every row count, column frequency and pairwise intersection is thereby identical
to fully matched. No descriptor matching is applied to the remapped backgrounds.
Keep all three mappings regardless of results; no outcome-dependent seed search.

Recompute the common training-union sequence graph using the existing MMseqs2
identity >=70%, bidirectional coverage >=80% protocol. Project one three-fold
StratifiedGroupKFold partition (seed 42) onto all 50 cohorts; stop if any fold is
single-class. Recompute external-to-training-union exclusion identically for all
conditions, retaining the frozen external components for reporting. Report losses
of external support; do not vary the exclusion rule to recover sample size.

Generate ALL train and external ESM-2 t33 650M representations together from
revision 08e4846e537177426273712802403f7ba8261b6c, float32, evaluation mode, mean
residue pooling excluding BOS/EOS/padding, CUDA TF32 disabled. This experiment
does not mix historical inherited vectors with new vectors. It is a new controlled
diagnostic, not an exact re-creation of the undocumented historical cache.
Use the existing standardized LR, C grid [0.01, 0.1, 1], training-only mean inner
fold AP selection, final full-cohort refit, seed 42 and four CPU threads.
Refit BOTH reference policies on the new common folds and regenerated features.

Evaluate all original 32 uM E. coli and S. aureus endpoints on the common new
70%-excluded cohort. Report every endpoint, including empty/single-class cases.
Report per-fit AP, mean paired contrasts against ordinary unmatched, P@10/20,
candidate Jaccard across the 45 construction pairs, and whole-rank Spearman.
P@k is not a ranking diagnostic if k >= cohort size. Tie breaks use sequence
strings. Pairwise summaries are descriptive; 45 dependent construction pairs,
mapping seeds and assay strains are not independent biological replicates.
No new significance tests or selective interval claims are planned.

Report actual background covariate distributions and achieved reuse counts.
Higher stability for the random high-reuse controls would establish a plausible
alternative explanation for the original stability observation, not isolate a
universal causal mechanism. If full matching remains more stable, reuse alone
is insufficient but other background differences remain. Neither result can
substitute for measured activity-ranking or yield evidence.

Write all results under results/bib_revision/reuse_control_20261011, without
altering historical outputs. Bind protocols, implementation, source cohorts,
measurements and staged outputs with SHA-256; cache only completed verified jobs.
