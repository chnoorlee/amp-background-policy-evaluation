# AMP background policy evaluation

Research code and public evidence for **The choice of negative training examples affects how models rank antimicrobial peptide candidates**. This is a retrospective methodological evaluation of benchmark design and experimental transfer.

The December 2026 update adds [computational evidence](docs/scientific-reports-computational-evidence.md) for maximum-cardinality matching, APEX outcome availability, pinned ESM-2 reconstruction, and MMseqs2 E-value sensitivity. The original saved-score replay remains documented below and is also available at [v1.0.0](https://github.com/chnoorlee/amp-background-policy-evaluation/tree/v1.0.0).

The experiments compare four ways to construct unlabelled background sequences for AMP annotation models. Background sequences are not experimentally confirmed inactive peptides. The public results show that annotation discrimination, transfer to selected measured-MIC panels, and stability of top-ranked candidates answer different questions. More stable candidate lists need not yield more active peptides.

## Run the public evidence replay

Use Python 3.13.9. The lightweight replay requires neither a GPU nor model downloads, authentication, training sequences, or deserialization of fitted estimators.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python code/public_metric_replay.py
python -m pytest tests -q
```

The replay verifies SHA-256 checksums, joins public native-unit measurements to saved scores, independently recomputes per-model AP/AUROC and the mean of ten paired fully-matched-minus-unmatched contrasts, and compares them with archived results. For the micromolar primary analysis it also recomputes P@10/P@20 using the frozen identifier tie rule and all leave-one-component-out effects. It fails on missing model/peptide pairs, changed files, ambiguous labels, or a numerical disagreement. The output is written to ignored `replay_output/`. This is arithmetic replay of saved predictions, not regeneration of model scores, sequence alignments, bootstrap intervals, embeddings, or independent biological replication.

Current runnable scope is listed in `metadata/public_datasets.json`. The primary micromolar release covers AMP-Diffusion, APEX and HydrAMP: 925 source cells, 112 scored identities, all 120 frozen models, and 20 distinct study/assay/strain endpoints at 32 uM after the frozen sequence70 exclusion. This includes all 11 primary endpoints with defined AP. The complete 29-endpoint inventory also retains the nine deepAMP endpoints whose adapted record-level data are omitted because of their license. Empty, single-class, non-numeric and otherwise excluded outcomes remain visible and are never imputed as inactive. Source sequences are replaced by stable SHA-256 identities; alignment membership is supplied as frozen evidence and cannot be independently regenerated from those hashes. Do not compare the absolute threshold numerically with the separately curated Nagarajan native ug/mL data: no mass-to-molar conversion or pooling is performed.

## Contents and scientific boundaries

- `code/bib_*.py` and their three local helper dependencies preserve the research implementations. Most complete training/reanalysis commands require separately acquired inputs; their presence does not make the public release a standalone full-training reproduction archive.
- `code/public_metric_replay.py` is an independent arithmetic implementation for the explicitly released evidence.
- `data/public/micromolar/` contains attributed source cells, eligibility and missingness fields, frozen membership/components, sequence-hashed model scores, all 29 endpoint inventory rows, and expected metrics and diagnostics. Published observations remain CC BY 4.0; see `THIRD_PARTY_NOTICES.md`. The smaller `data/public/ampdiffusion/` subset is retained as a separately usable example.
- `data/bib_revision/independent_source_20261011/` contains the CC0 Nagarajan supplementary table and derived curation, with published failed designs preserved, author-designated MBC cells identified, and native ug/mL values kept separate. Completed prediction/evaluation receipts bind 2,400 scores from 120 frozen models. The replay recomputes 4,320 per-model metric rows and 216 paired means across the pooled source, both design phases, three native thresholds and two overlap filters. Screening, stability, membership and component-influence tables are also released; the replay currently checks AP/AUROC and paired means for this source. `metadata/nagarajan_feature_provenance.json` preserves the pinned extraction and aggregate cache-compatibility receipt without redistributing historical training sequences.
- `data/public/reuse_control/` contains 5,600 sequence-hashed scores from 50 separately fitted models, the diagnostic's own 112-identity cohort (107 retained after sequence70 exclusion), and frozen canonical-sequence sort ordinals for reproducible ties. Replay recomputes 1,000 AP/P@10/P@20 rows, 100 condition summaries and 4,500 between-construction stability pairs across twenty licensed endpoints. All 29 endpoint aggregates, five completed stage receipts, background-overlap and covariate summaries are supplied under `results/bib_revision/reuse_control_20261011/`. Its P@k is unavailable when fewer than k candidates remain; top-k Jaccard is unavailable when selecting all candidates.
- `results/bib_revision/` contains aggregate contrasts, candidate-stability summaries, matchability results, and endpoint influence/availability diagnostics. Undefined and single-class endpoints remain visible. Ten construction seeds are not ten independent biological studies.
- `metadata/omitted_inputs.json` records exact hashes of omitted dependencies in the tested local archive. `docs/DATA_ACQUISITION.md` explains sources, versions and limitations. No redistribution right is asserted for those omitted inputs.

The completed negative-pool reuse control is a separately frozen diagnostic with five conditions and ten constructions each. Its random controls preserve the matched pool's reuse incidence while changing sequence identities; they do not isolate an independent causal effect of every matched sequence property. Reuse mapping and fresh model fitting require omitted training inputs; the public replay checks the saved-score results. Historical ESM-cache model revisions and historical APD3/UniProt release dates were not completely recorded. A later regenerated feature extraction cannot retroactively establish that provenance. The selected assay panels are small and not samples from a defined screening population; source-level relatedness, chemistry, missing outcomes, and class imbalance limit generalization.

## Complete local workflows

The original workflow sources are provided for inspection and use after acquiring the omitted inputs under their applicable terms. The public `requirements.txt` pins the validated lightweight replay runtime. `requirements-research.txt` lists additional versions recorded in the research environment; it is not a claim that every GPU/platform combination has been validated. MMseqs2 v15-6f452 was used for sequence checks; the original runner expects the documented local WSL/Linux installation layout.

Examples of research entry points (not standalone public-replay commands):

```text
python code/bib_benchmark.py --help
python code/bib_background_robustness.py --help
python code/bib_independent_source.py --help
python code/bib_reuse_control.py --help
```

The helper `real_data_pipeline.py` is retained for imported FASTA/filter routines. Historical comments or unrelated legacy routines in it are not the research claims of this manuscript; the current protocol and `bib_` entry points define the evaluated study.

## Attribution and license

Original project code and original documentation are MIT licensed. Third-party observations retain their own terms, as described in `THIRD_PARTY_NOTICES.md`. Attribute the underlying experimental studies when reusing their observations. A public GitHub commit is a version identifier, not a DOI or journal decision; no permanent archive DOI is claimed.

Source publications:

- Torres et al. (2025), *Generative latent diffusion language modeling yields anti-infective synthetic peptides*, [DOI: 10.1016/j.celbio.2025.100183](https://doi.org/10.1016/j.celbio.2025.100183).
- Wan et al. (2024), *Deep-learning-enabled antibiotic discovery through molecular de-extinction*, [DOI: 10.1038/s41551-024-01201-x](https://www.nature.com/articles/s41551-024-01201-x).
- Szymczak et al. (2023), *Discovering highly potent antimicrobial peptides with deep generative model HydrAMP*, [DOI: 10.1038/s41467-023-36994-z](https://www.nature.com/articles/s41467-023-36994-z).
- Nagarajan et al. (2019), [Data 4(1), 27, DOI: 10.3390/data4010027](https://doi.org/10.3390/data4010027).

Please report issues with the exact repository commit, Python environment, command and replay receipt. Do not upload credentials, proprietary datasets, or third-party material without redistribution permission.
