# Computational evidence for the December 2026 manuscript revision

This release accompanies *The choice of negative training examples affects how models rank antimicrobial peptide candidates*. It contains code for four retrospective sensitivities, saved numerical results and provenance. The additional analyses were performed in November 2026. The original [v1.0.0 release](https://github.com/chnoorlee/amp-background-policy-evaluation/tree/v1.0.0) remains the reference for the three public arithmetic replays run by `code/public_metric_replay.py`.

| Analysis | Implementation | Evidence |
| --- | --- | --- |
| Maximum-cardinality expansion | [`sr_revision_matching.py`](../code/sr_revision_matching.py) | [Matching](../results/bib_revision/scientific_reports_revision_20261114/matching), including assignments, a sparse eligibility graph, a minimum vertex cover, nested evaluation outputs, and [external metrics](../results/bib_revision/scientific_reports_revision_20261114/matching/external/analysis) |
| APEX outcome availability | [`sr_revision_availability.py`](../code/sr_revision_availability.py) | [Availability](../results/bib_revision/scientific_reports_revision_20261114/availability), including the candidate–assay inventory, covariate contrasts, and frozen-model scores |
| Pinned ESM-2 reconstruction | [`sr_revision_pinned.py`](../code/sr_revision_pinned.py) | [Pinned internal evaluation](../results/bib_revision/scientific_reports_revision_20261114/pinned_internal), including split identity checks, paired metrics, and archived predictions |
| MMseqs2 E-value sensitivity | [`sr_revision_evalue.py`](../code/sr_revision_evalue.py) | [E-value sensitivity](../results/bib_revision/scientific_reports_revision_20261114/evalue), including component assignments, class counts, and saved fits |

## Using the evidence

The matching graph is a SciPy sparse matrix. Its zero-based row indices correspond to `amp_index` in `matching/membership.csv`. Its column indices correspond to `candidate_index` in `matching/candidate_vertex_cover.csv`. The graph and tables allow verification of the matching and vertex-cover certificate. Recomputing the biochemical eligibility rules requires the original sequence inputs.

For nested evaluation, compute pooled AP from the out-of-fold predictions for each policy, scheme, seed and model. The archived fold and seed metrics are supplied separately. For external transfer, keep the source, assay, strain, units, threshold and overlap filter distinct. APEX `N.A.` records represent unresolved outcomes. Construction seeds reflect variation across fitted models. Intervals based on external components condition on the observed sources and fitted constructions.

The [SHA-256 inventory](../metadata/scientific_reports_evidence_inventory.json) gives the sizes and hashes of the added code and evidence. It records the source archive hash and the row selection for the two public external tables. The public membership covers AMP-Diffusion, APEX and HydrAMP records. All released external scores link to identities in that membership. Aggregate endpoint results retain all source groups. See the [data attribution and licenses](../THIRD_PARTY_NOTICES.md#december-2026-computational-evidence).

Archived run receipts refer to original inputs and outputs and can include hashes of omitted files or of earlier sequence-bearing forms. Use the public inventory to verify this release. The analysis scripts document the original workflows. Fresh fitting, extraction and alignment require the original input layout, training snapshots, published assay sources, model assets and research environment. See [data acquisition](DATA_ACQUISITION.md) for source conditions. These result files support numerical inspection of the reported retrospective analyses.

## Computational assistance

The research record documents use of OpenAI Codex for literature and provenance checks, analysis code development and execution, result-linked tables and figures, and substantial language revision. The November 2026 revision used GPT-6. Exact model identifiers for earlier sessions were not retained. Study authors are responsible for the underlying evidence and interpretation.
