# Additional primary-source audit and native-unit transfer, 11 October 2026

This extension adds a complete published 20-peptide panel from a separately led study. It does not represent new wet-laboratory work, prospective replication, clinical susceptibility testing, or 600 independent peptide observations. The native mass-concentration endpoints remain separate from every micromolar endpoint in the previous analyses.

## Source inventory and acquisition

The candidate list was inherited from `BMC_REVISION_PLAN_20261011.md` and the earlier `mass_assay_transfer_protocol_20260914.md`. This was a bounded targeted search, not a systematic review. Source inclusion was decided before computing any new-source model scores. The authors' observed sequences and MIC labels were inspected to determine whether the candidates supplied usable class and sequence-family support; this extension is therefore not an entirely prospectively registered study.

| Candidate | Primary source reviewed | Decision before scoring |
|---|---|---|
| Nagarajan et al. 2019 | [Data article, DOI 10.3390/data4010027](https://www.mdpi.com/2306-5729/4/1/27), publisher PDF/XML, supplementary Table S1 CSV | Retain all 20 published peptides; evaluate the two prespecified MIC species in native ug/mL. Preserve all 600 cells, including failed designs and excluded MBC cells. |
| Das et al. 2021 | [Nature Biomedical Engineering article](https://www.nature.com/articles/s41551-021-00689-x), complete supplementary PDF, reporting summary and [2021 correction](https://www.nature.com/articles/s41551-021-00771-4) | Preserve 31 printed sequences and 62 MIC cells. Do not score in this extension: very sparse active class and unresolved printed roster/caption discrepancy. |
| deepAMP | Previously archived [primary article](https://doi.org/10.1038/s41467-024-51933-2) | Retain earlier exclusion as the main remedy for low family support: one Penetratin reference and 29 close variants; no new scores or computed family count claimed. |
| LLAMP | Previously audited [primary article](https://doi.org/10.1093/bib/bbaf343) | Retain earlier feasibility-only status: small rounds and discrepancy between supplementary concentration ceiling and main table. |
| LBD-family study | Previously audited [primary article](https://doi.org/10.1016/j.jare.2024.02.016) | Retain earlier feasibility-only status: few family-related experimental peptides, low class support, and no strain accession identifiers. |

The publisher landing page for Nagarajan was intermittently denied, but the primary publisher-hosted [PDF](https://mdpi-res.com/data/data-04-00027/article_deploy/data-04-00027.pdf), [XML](https://mdpi-res.com/data/data-04-00027/article_deploy/data-04-00027.xml), and [supplementary ZIP](https://mdpi-res.com/data/data-04-00027/article_deploy/data-04-00027-s001.zip) were successfully downloaded. Nature's article and supplementary files were acquired directly from its publisher servers. The Harvard author page was a candidate access route, not the provenance of the retained files.

`data/bib_revision/independent_source_20261011/download_manifest.json` records exact URLs, bytes and SHA-256 hashes. The Nagarajan PDF was downloaded before the detailed request log began, so its exact request time is explicitly unknown; the audit date and hash are retained. A second publisher ZIP route returned identical bytes and is recorded as a mirror, not an additional dataset. Raw source files and excluded records remain local.

## Nagarajan roster and assay semantics

The supplement reports 20 unique canonical peptide sequences crossed with 30 cultures, yielding 600 cells. The article's Table 2 marks five cultures as MBC rather than MIC: N. mucosa, M. luteus, C. pseudotuberculosis, M. smegmatis and C. albicans. Consequently, the archive has 500 MIC cells and 100 author-designated MBC cells. These designations are preserved even though the supplementary column is generically called MIC. No MBC observation enters the primary MIC analysis.

All 600 native concentration cells were independently cross-checked between supplementary CSV and publisher XML Table 2. The raw supplement and curated tables preserve the peptide identifier, canonical sequence, culture identifier, original cell text, relation, native units, endpoint type, source row and SHA-256. Terminal chemistry is not resolved by the reviewed synthesis description and remains explicitly unknown. The supplement's author-provided micromolar values are retained in `reported_uM_raw` solely for provenance; they are not used for labels, conversion, pooling or inference.

In this source only, Section 2.1 and the Table 2 caption explicitly define blank cells as MIC >128 ug/mL. Therefore all 362 blanks retain their original empty text and a separate source-supported right-censoring bound. This is not a missing-as-inactive assumption or a rule for other studies. The reported dilution series is 0.25–128 ug/mL; the twofold broth microdilution procedure and the separate MBC readout remain distinguishable.

The two prespecified species and their source-confirmed strains are E. coli K12 MG1655 and S. aureus MTCC 3160. The operational analytical thresholds are 16, 32 and 64 ug/mL, with 32 primary. These are not clinical breakpoints. At the primary threshold, E. coli has seven active and thirteen inactive peptides; S. aureus has one active and nineteen inactive peptides. Repeated species/culture measurements do not increase the effective number of peptide units beyond twenty.

The roster includes ten initially unfiltered designs NN2_0000–NN2_0009 and ten later designs NN2_0018–NN2_0055 selected using charge and amphiphilicity filters. The later designs had previously been reported. Both groups are retained, and the reported design phase is preserved explicitly. At 32 ug/mL, E. coli phase counts are 1/10 active initially and 6/10 later; S. aureus counts are 0/10 initially and 1/10 later. Pooled ranking could exploit this phase-related separation; within-phase descriptive contrasts and class counts are therefore required alongside the pooled results. Neither phase is a randomized sample from a common deployment population.

The dataset declares **CC0** on article page 1; the article is CC BY 4.0. Those declarations support sharing the Nagarajan source and derived measurements with attribution. The Das raw PDF's redistribution rights were not confirmed, so its presence in this local audit does not authorize automatic public redistribution.

## Das supplementary roster audit

Das SI page 23 prints 21 sequences in Table 7, although the caption says twenty, and 10 sequences in Table 8, although its caption says eleven. All 31 printed unique sequences were retained rather than truncating one row or inventing a missing sequence. The available correction addresses competing interests, not these table counts. Each sequence has E. coli ATCC 25922 and S. aureus ATCC 29737 MIC values in ug/mL. C-terminal amidation is explicit in the SI synthesis description and the printed `-CONH2` sequences. Exact values and `>` inequalities are retained independently. This yields `das2021_curated_measurements.csv` with 62 observations and an explicit not-scored status.

Only two sequences have strong reported activity at the 32 ug/mL threshold, so this candidate does not supply balanced additional class support. Its measurements were excluded before scores were generated, not after observing a model effect. The unresolved caption discrepancy is documented as source uncertainty; it is not evidence that the printed measurements are false.

## Sequence exclusion and frozen evaluation

The twenty Nagarajan sequences were searched against the original repeated-background training union of 27,348 sequences, and against one another, using the existing MMseqs2 runner with four threads. The frozen exclusion rule requires at least 70% sequence identity and 80% coverage in both directions. All twenty are exact-disjoint and direct-70%-neighbor-disjoint from that training union. The external 70% graph has twenty connected components. This is an observed result of the archived alignments, not an estimate from visual sequence similarity. Twenty components under this operational sequence rule are not twenty independently sampled biological lineages or laboratories. It does not prove that no prior source contributed to any public database or language-model pretraining corpus.

The protocol was frozen on 11 October 2026 at 09:28:55 UTC after source-label feasibility inspection but before new-source predictions. An explicitly recorded correction at 09:30:33 UTC replaced shorthand policy names with their exact existing artifact names before scoring. All input file hashes are bound to the protocol. No admission, threshold, feature selection, tuning, training-set selection or model fit uses the new-source model results.

The evaluation uses the existing 120 fitted models: four negative-set construction policies, three representations and ten paired construction seeds. The primary estimand is the mean of the ten fully-matched-minus-original-unmatched AP differences, not AP of an averaged prediction ensemble. AUROC is secondary. The primary analysis is ESM at 32 ug/mL under the sequence70-disjoint filter; exact-disjoint results and 16/64 ug/mL endpoints are retained as sensitivity/descriptive conditions. The historical models are loaded only after their recorded SHA-256 values match.

The completed ESM extraction used the pinned `facebook/esm2_t33_650M_UR50D` revision `08e4846e537177426273712802403f7ba8261b6c`, float32 and the last-hidden-state residue mean excluding BOS/EOS/padding. All twenty new vectors were generated explicitly on CPU with four threads, avoiding concurrent GPU allocation with the separate reuse-policy experiment. The frozen historical cache was used only for ten-sequence numerical compatibility verification, never to replace an external vector. Minimum verification cosine was 0.9999999404 and maximum relative error was 4.7102e-7. The safetensors SHA-256 was `a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0`, matching the fitted models' feature provenance. Extraction and compatibility verification took 11.9 seconds after model loading. The feature receipt records Torch 2.11.0+cu128 and Transformers 5.8.0; the CUDA-capable package did not change the explicit CPU execution device. The checkpoint's unused language-model head and newly initialized unused pooler did not enter residue-mean features.

For primary whole-panel ESM comparisons, 2,000 resamples draw frozen external sequence components, conditional on the ten fitted construction pairs and this selected study. Intervals require at least five observations per class and five components. S. aureus fails the class gate and receives no interval. The intervals are descriptive and pointwise; neither the class gate nor an interval excluding zero establishes adequate power, multiplicity-adjusted confirmation or independent prospective replication. Leave-one-component-out contrasts assess sensitivity to individual external units.

P@10 and P@20, pairwise top-k Jaccard, and rank Spearman correlations are descriptive. In this twenty-member source, P@20 selects the entire panel and equals prevalence, so it is explicitly labelled exhaustive rather than used as ranking evidence. The 45 seed-pair comparisons share fitted models and are not independent samples. The same general AMP classifiers score the same twenty sequences for both species; only their assay labels change. Repeated rank-stability values across species or budgets are not additional independent evidence.

## Execution and output contract

Run from the project root:

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:HF_HUB_OFFLINE='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
.venv-bib/Scripts/python.exe -m pytest tests/test_bib_independent_source.py -q
.venv-bib/Scripts/python.exe code/bib_independent_source.py curate
.venv-bib/Scripts/python.exe code/bib_independent_source.py align
.venv-bib/Scripts/python.exe code/bib_independent_source.py features
.venv-bib/Scripts/python.exe code/bib_independent_source.py predict
.venv-bib/Scripts/python.exe code/bib_independent_source.py evaluate
```

The feature stage requires the exact pinned safetensors checkpoint already available locally; it does not download an alternative model or silently change devices. The fitted model runtime uses scikit-learn 1.9.0, and loading raises on a scikit-learn version mismatch rather than silently evaluating a model from another version. The stage receipts bind source curation, alignment, frozen protocol, generated features, historical model bytes and final output hashes. `probabilities.csv` contains every frozen model score; `per_model_metrics.csv` and `endpoint_summary.csv` preserve every species/threshold/filter/phase combination including undefined single-class phases. Additional outputs contain endpoint membership, individual-component influence, screening budgets and all dependent stability pairs. Model outcome interpretation must use the completed evaluation receipt and measured values, not merely the existence of this code or protocol.

Execution completed for all 120 hash-verified historical models without fitting or tuning. The output inventory is 2,400 probability rows, 4,320 per-model metric rows, 216 endpoint-summary rows, 80 screening rows, 360 dependent stability-pair rows, 240 endpoint-membership rows and 80 component-influence rows. The four targeted source-semantics tests passed. Initial local execution failures were resolved before scoring: the offline model resolver now requests only required checkpoint files, and the shared environment's missing audio-import compatibility dependencies were repaired. Scientific package versions remained as recorded in the receipts. The test command disables unrelated inherited user-site pytest plugins. Raw feature verification receipts contain ten historical training sequences, so those receipts belong in the local archive and must not be copied unchanged to the public source-data release.

## Observed frozen-model results

At the primary native 32 ug/mL threshold, the whole-panel ESM E. coli result is modest and inconclusive: mean AP increased from 0.450539 to 0.516253, a paired difference of +0.065714, with a conditional pointwise 95% interval of [−0.192987, +0.322076]. Mean AUROC increased from 0.565934 to 0.646154, a difference of +0.080220 [−0.217924, +0.357310]. Both intervals used 1,998 valid two-class resamples of 2,000 requested draws. Nine of the ten paired AP differences were positive, but the ten fits are repeated constructions on shared training data, not ten independent biological replications.

| Primary endpoint | Representation | Original mean AP | Matched mean AP | Mean paired AP difference | Original mean AUROC | Matched mean AUROC |
|---|---|---:|---:|---:|---:|---:|
| E. coli, 7 active / 13 inactive | ESM | 0.450539 | 0.516253 | +0.065714 | 0.565934 | 0.646154 |
| E. coli, 7 / 13 | Descriptors35 | 0.580771 | 0.644377 | +0.063606 | 0.643956 | 0.684615 |
| E. coli, 7 / 13 | Three covariates | 0.317479 | 0.433952 | +0.116472 | 0.309890 | 0.439560 |
| S. aureus, 1 / 19 | ESM | 0.071659 | 0.072214 | +0.000554 | 0.300000 | 0.315789 |
| S. aureus, 1 / 19 | Descriptors35 | 0.051374 | 0.052368 | +0.000994 | 0.026316 | 0.047368 |
| S. aureus, 1 / 19 | Three covariates | 0.111667 | 0.111111 | −0.000556 | 0.578947 | 0.578947 |

Original and matched denote `original_unmatched` and `fully_matched`; means are across the same ten fitted construction seeds. Every other policy, including length-only and covariate-only matching, remains in `per_model_metrics.csv`. The S. aureus ESM contrast is essentially null and has no interval because the endpoint contains only one active peptide. Its four positive, three negative and three zero AP contrasts are all retained. The results do not establish that ESM outperforms the descriptor control or that full matching is universally the best policy.

| ESM phase at 32 ug/mL | Active / inactive | Mean paired AP difference | Mean paired AUROC difference |
|---|---:|---:|---:|
| E. coli, initial unfiltered | 1 / 9 | +0.290000 | +0.222222 |
| E. coli, later filtered | 6 / 4 | +0.025681 | +0.058333 |
| S. aureus, initial unfiltered | 0 / 10 | Undefined | Undefined |
| S. aureus, later filtered | 1 / 9 | +0.000119 | +0.022222 |

The phase contrasts are descriptive only. In particular, the larger initial-phase E. coli difference depends on one active peptide. At the prespecified secondary thresholds, whole-panel E. coli ESM AP differences were +0.220873 at 16 ug/mL (5 / 15) and +0.026333 at 64 ug/mL (9 / 11). Neither replaces the primary 32 ug/mL comparison. S. aureus labels and results were unchanged across the three thresholds. Exact-disjoint and sequence70-disjoint conditions have identical members and therefore identical results.

E. coli's primary AP direction is sensitive to one sequence: omitting active peptide NN2_0029 (`RKFRKILHRARKWI`, later filtered phase, component 14) changes the mean difference to −0.017077. The other nineteen leave-one-component contrasts remain positive; the overall range is [−0.017077, +0.153028]. E. coli AUROC differences remain positive under all twenty omissions. For S. aureus, omission of the only active peptide makes AP and AUROC undefined; five other omissions yield negative AP differences. Thus the primary E. coli improvement is not robust to every individual-unit deletion.

Mean E. coli P@10 increased from 0.39 to 0.46, corresponding to 3.9 versus 4.6 active selections across the ten fits. S. aureus P@10 decreased from 0.01 to 0.00. P@20 selected every peptide and equals prevalence (0.35 and 0.05 respectively), providing no ranking evidence. Mean top-10 Jaccard increased from 0.621 to 0.903 and mean rank Spearman from 0.775 to 0.914. These stability values are the same for both species because the same sequence scores are used; their 45 overlapping seed pairs are not independent observations. Greater selection stability did not guarantee improved assay yield for S. aureus.

This panel can provide an additional bounded transfer test from a distinct study. Its small roster, phase-based selection, one-positive S. aureus endpoint, unencoded chemistry and conditional reuse of historical fitted models remain limitations. It cannot by itself close the prospective validation or broad external-validity requirements for a publication claim.
