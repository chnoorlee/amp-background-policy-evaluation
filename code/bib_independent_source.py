"""Audit newly acquired experimental panels before frozen-model scoring.

The primary analysis of Nagarajan 2019 remains in its native ug/mL units.
Published blank cells have a source-specific >128 interpretation, never a
generic missing-as-inactive rule. Author-designated MBC measurements are kept
in the archive and excluded from MIC evaluation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/bib_revision/independent_source_20261011"
CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")
MBC_ORGANISMS = {"N.mucosa", "M.luteus", "C.pseudotuberculosis", "M.smegmatis", "C.albicans"}
TARGETS = {"E.coli": ("Escherichia coli", "K12 MG1655"), "S.aureus": ("Staphylococcus aureus", "MTCC 3160")}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Refuse to publish an empty curation table")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def native_measurement(raw: str, *, blank_is_reported_gt128: bool = False) -> tuple[str, float]:
    raw = raw.strip()
    if not raw:
        if blank_is_reported_gt128:
            return ">", 128.0
        raise ValueError("A blank without explicit source semantics is unknown")
    match = re.fullmatch(r"(>)?(\d+(?:\.\d+)?)", raw)
    if not match or float(match[2]) <= 0:
        raise ValueError(f"Unsupported MIC text: {raw!r}")
    return match[1] or "=", float(match[2])


def canonical_sequence(sequence: str) -> str:
    if not sequence or not set(sequence).issubset(CANONICAL):
        raise ValueError(f"Noncanonical sequence {sequence!r}")
    return sequence


def nagarajan_rows(directory: Path) -> list[dict]:
    raw_path = directory / "Table_S1.csv"
    with raw_path.open(encoding="utf-8", newline="") as handle:
        raw = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(handle)]
    if len(raw) != 600 or len({r["peptide_sequence"] for r in raw}) != 20:
        raise ValueError("Nagarajan supplementary roster changed")
    if len({(r["peptide_name"], r["organism"], r["culture_ID"]) for r in raw}) != 600:
        raise ValueError("Duplicated or incomplete peptide-culture pairs")
    # Independently cross-check every native-unit cell against the publisher's
    # XML Table 2, including the five rows explicitly labeled as MBC.
    xml = ET.parse(directory / "data-04-00027.xml").getroot()
    table = xml.find(".//table-wrap[@id='data-04-00027-t002']")
    if table is None:
        raise ValueError("Publisher Table 2 not found")
    trs = table.findall(".//tr")
    names = ["NN2_" + "".join(cell.itertext()).strip() for cell in trs[1]]
    by_name = {(r["peptide_name"], r["organism"], r["culture_ID"]): r for r in raw}
    for tr in trs[2:32]:
        cells = ["".join(cell.itertext()).strip() for cell in tr]
        organism = cells[0].replace(" ", "").replace("*", "")
        if organism == "C.pseudoTB":
            organism = "C.pseudotuberculosis"
        culture = cells[1].replace(" ", "")
        if ("*" in cells[0]) != (organism in MBC_ORGANISMS):
            raise ValueError("MBC annotation disagrees between protocol and source")
        if len(cells[2:]) != 20:
            raise ValueError("Publisher table has an unexpected peptide count")
        for name, cell in zip(names, cells[2:]):
            if by_name[(name, organism, culture)]["MIC(ug/ml)"] != cell:
                raise ValueError(f"CSV/XML mismatch: {name}, {organism}, {culture}")
    result = []
    for i, raw_row in enumerate(raw, start=2):
        relation, value = native_measurement(raw_row["MIC(ug/ml)"], blank_is_reported_gt128=True)
        organism = raw_row["organism"]
        endpoint_type = "MBC_as_reported" if organism in MBC_ORGANISMS else "MIC"
        primary = organism in TARGETS and endpoint_type == "MIC"
        species, strain = TARGETS.get(organism, (organism, raw_row["culture_ID"]))
        if primary and raw_row["culture_ID"].replace(" ", "") != strain.replace(" ", ""):
            raise ValueError(f"Primary strain differs from frozen protocol: {organism}")
        result.append({
            "study_id": "Nagarajan2019", "assay_id": "TableS1_native_mass",
            "peptide_id": raw_row["peptide_name"], "sequence": canonical_sequence(raw_row["peptide_sequence"]),
            "species": species, "strain": strain, "organism_raw": organism, "culture_id_raw": raw_row["culture_ID"],
            "endpoint_type": endpoint_type, "mic_original": raw_row["MIC(ug/ml)"],
            "mic_relation": relation, "mic_value": value, "mic_unit": "ug/mL",
            "reported_uM_raw": raw_row["MIC(uM)"], "uM_used_for_analysis": False,
            "blank_semantics": "source_explicit_gt128_ug_mL" if not raw_row["MIC(ug/ml)"] else "not_blank",
            "terminal_chemistry": "not_resolved_in_primary_synthesis_section", "sequence_representation_limit": "modifications_not_encoded",
            "design_phase": "initial_unfiltered_0000_0009" if int(raw_row["peptide_name"].split("_")[1]) < 10 else "later_charge_amphiphilicity_filtered",
            "primary_species_eligible": primary,
            "exclusion_reason": "" if primary else ("author_designated_MBC" if endpoint_type != "MIC" else "outside_frozen_two_species_scope"),
            "source_file": "Table_S1.csv", "source_location": f"CSV row {i}; main Table 2",
            "source_sha256": digest(raw_path), "source_doi": "10.3390/data4010027", "dataset_license": "CC0_as_declared_on_article_page1",
        })
    return result


def das_rows(directory: Path) -> list[dict]:
    source = directory / "das2021_supplement.txt"
    text = source.read_text(encoding="utf-8")
    # Every explicitly printed sequence/MIC row on the Table 7/8 page is
    # retained; incorrect caption counts are not used to truncate the roster.
    matches = re.findall(r"^\s*([ACDEFGHIKLMNPQRSTVWY]+)-CONH2\s+(>?\d+(?:\.\d+)?)\s+(>?\d+(?:\.\d+)?)\s*$", text, re.M)
    if len(matches) != 31 or len({row[0] for row in matches}) != 31:
        raise ValueError("Das SI printed row inventory is not the audited 31 sequences")
    result = []
    for i, (sequence, saureus, ecoli) in enumerate(matches):
        table = 7 if i < 21 else 8
        for species, strain, raw in [("Staphylococcus aureus", "ATCC 29737", saureus), ("Escherichia coli", "ATCC 25922", ecoli)]:
            relation, value = native_measurement(raw)
            result.append({"study_id": "Das2021", "table": table, "sequence": canonical_sequence(sequence),
                           "sequence_raw": sequence + "-CONH2", "terminal_chemistry": "C_terminal_amide_explicit",
                           "species": species, "strain": strain, "mic_original": raw, "mic_relation": relation,
                           "mic_value": value, "mic_unit": "ug/mL", "source_location": f"SI p23 Table {table} printed row {i+1 if table == 7 else i-20}",
                           "source_sha256": digest(directory / "das2021_supplement.pdf"), "source_doi": "10.1038/s41551-021-00689-x",
                           "evaluation_status": "not_scored_sparse_active_and_caption_roster_discrepancy",
                           "redistribution": "rights_not_confirmed_raw_pdf_local_audit_only"})
    return result


def curate(directory: Path) -> dict:
    nagarajan = nagarajan_rows(directory)
    das = das_rows(directory)
    write_csv(directory / "nagarajan2019_curated_measurements.csv", nagarajan)
    write_csv(directory / "das2021_curated_measurements.csv", das)
    sequences = sorted({r["sequence"] for r in nagarajan})
    universe = [{"sequence_id": f"n{i:05d}", "sequence": s} for i, s in enumerate(sequences)]
    write_csv(directory / "universe.csv", universe)
    (directory / "universe.fasta").write_text("".join(f">{r['sequence_id']}\n{r['sequence']}\n" for r in universe), encoding="ascii")
    receipt = {"nagarajan_rows": len(nagarajan), "nagarajan_sequences": len(sequences), "nagarajan_mic_rows": sum(r["endpoint_type"] == "MIC" for r in nagarajan),
               "nagarajan_mbc_rows": sum(r["endpoint_type"] != "MIC" for r in nagarajan), "nagarajan_published_blanks_gt128": sum(not r["mic_original"] for r in nagarajan),
               "nagarajan_primary_species_rows": sum(r["primary_species_eligible"] for r in nagarajan), "independent_csv_xml_native_cells_verified": 600,
               "das_printed_sequences": 31, "das_printed_table7_rows": 21, "das_caption_table7_rows": 20, "das_printed_table8_rows": 10, "das_caption_table8_rows": 11,
               "das_mic_rows": len(das), "das_correction": "2021-06-28 competing-interest statement only; roster discrepancy unresolved",
               "files": {name: digest(directory / name) for name in ["Table_S1.csv", "data-04-00027.xml", "nagarajan2019_curated_measurements.csv", "das2021_supplement.pdf", "das2021_curated_measurements.csv", "universe.csv", "universe.fasta"]},
               "analysis_performed": False}
    (directory / "curation_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def align(directory: Path) -> dict:
    import pandas as pd
    from bib_alignments import search
    from bib_benchmark import sequence_groups
    from bib_assay_transfer import alignment_edges
    from bib_external_evaluation import common_cohorts, validate_external_alignment_manifest

    training_dir = ROOT / "results/bib_revision/background_robustness_20260914/prepared"
    universe, training = pd.read_csv(directory / "universe.csv"), pd.read_csv(training_dir / "universe.csv")
    for name, target in [("training", training_dir / "universe.fasta"), ("external", directory / "universe.fasta")]:
        destination = directory / "alignments" / name
        if not (destination / "manifest.json").is_file():
            search(directory / "universe.fasta", target, destination, threads=4)
        validate_external_alignment_manifest(destination / "edges.tsv", directory / "universe.fasta", target)
    external = alignment_edges(directory / "alignments/external/edges.tsv", set(universe.sequence_id), set(universe.sequence_id), True)
    neighbors = alignment_edges(directory / "alignments/training/edges.tsv", set(universe.sequence_id), set(training.sequence_id))
    cohorts = common_cohorts(universe, training, neighbors)
    cohorts["component70"], _ = sequence_groups(universe.sequence_id.tolist(), external, 0.7)
    cohorts.to_csv(directory / "cohorts.csv", index=False)
    receipt = {"training_union_n": len(training), "external_n": len(universe), "exact_disjoint_n": int(cohorts.exact_disjoint.sum()),
               "sequence70_disjoint_n": int(cohorts.sequence70_disjoint.sum()), "external_components": int(cohorts.component70.nunique()),
               "training_fasta_sha256": digest(training_dir / "universe.fasta"), "cohorts_sha256": digest(directory / "cohorts.csv")}
    (directory / "alignment_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def protocol_binding(directory: Path) -> dict:
    protocol = json.loads((directory / "evaluation_protocol.json").read_text(encoding="utf-8"))
    for name, expected in protocol["input_sha256"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Frozen source input changed: {name}")
    if protocol["unit"] != "ug/mL" or protocol["mass_to_molar_conversion"]:
        raise ValueError("Native-unit protocol changed")
    return protocol


def cpu_esm_embeddings(sequences: list[str], destination: Path) -> tuple:
    """Generate every external vector on CPU using the original pinned weights.

    The existing training cache is used only as a numerical compatibility check;
    none of its vectors are substituted for the new-source sequences.
    """
    import importlib.metadata
    import time
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    from bib_external_evaluation import ESM_MODEL, ESM_REVISION, EXTERNAL_PROTOCOL, compare_embeddings, mean_pool_residues, valid_sequence

    destination.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    snapshot = Path(snapshot_download(
        ESM_MODEL, revision=ESM_REVISION, local_files_only=True,
        allow_patterns=["config.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", "model.safetensors"],
    ))
    weight_paths = sorted(snapshot.glob("*.safetensors"))
    if not weight_paths:
        raise FileNotFoundError("Pinned safetensors checkpoint is not available locally; no implicit download or GPU fallback")
    frozen = json.loads((ROOT / "results/bib_revision/background_esm_20260914_run2/embedding_metadata.json").read_text())
    weight_hashes = {path.name: digest(path) for path in weight_paths}
    if weight_hashes != frozen["weights_sha256"]:
        raise ValueError("Local CPU ESM checkpoint differs from frozen fitted-model checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    model = AutoModel.from_pretrained(str(snapshot), local_files_only=True).float().eval().to("cpu")
    started = time.perf_counter()

    def infer(batch_sequences: list[str]) -> np.ndarray:
        encoded = tokenizer(batch_sequences, add_special_tokens=True, padding=True, truncation=False, return_tensors="pt")
        if not np.array_equal(encoded["attention_mask"].sum(dim=1).numpy(), np.array([len(sequence) + 2 for sequence in batch_sequences])):
            raise ValueError("ESM tokenizer does not represent each residue exactly once")
        with torch.inference_mode():
            return mean_pool_residues(model(**encoded).last_hidden_state, encoded["attention_mask"]).numpy().astype(np.float32)

    cache_path = ROOT / "results/strong_baselines/embedding_cache/facebook__esm2_t33_650M_UR50D_embeddings.npz"
    with np.load(cache_path, allow_pickle=True) as archive:
        cached_sequences = archive["sequences"].tolist()
        cached_vectors = archive["embeddings"].astype(np.float32)
    if len(set(cached_sequences)) != len(cached_sequences):
        raise ValueError("Historical ESM verification cache has duplicate sequences")
    cached_index = {sequence: i for i, sequence in enumerate(cached_sequences)}
    eligible = sorted(sequence for sequence in cached_sequences if valid_sequence(sequence))
    check_sequences = [eligible[i] for i in np.linspace(0, len(eligible)-1, EXTERNAL_PROTOCOL["embedding_check"]["n"], dtype=int)]
    check_vectors = np.vstack([infer(check_sequences[i:i+4]) for i in range(0, len(check_sequences), 4)])
    check = compare_embeddings(cached_vectors[[cached_index[sequence] for sequence in check_sequences]], check_vectors)
    check.update({"sequences": check_sequences, "resolved_revision": ESM_REVISION})
    (destination / "embedding_cache_verification.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    if not check["passed"]:
        raise ValueError("CPU embeddings fail numerical compatibility with frozen training representation")
    matrix = np.vstack([infer(sequences[i:i+4]) for i in range(0, len(sequences), 4)])
    if matrix.shape != (len(sequences), 1280) or not np.isfinite(matrix).all():
        raise ValueError("Invalid generated CPU ESM features")
    metadata = {"model": ESM_MODEL, "revision": ESM_REVISION, "weights_sha256": weight_hashes,
                "inherited_cache_sha256": digest(cache_path), "pooling": "last_hidden_state_mean_excluding_BOS_EOS_padding",
                "dtype": "float32", "tf32": False, "device": "cpu", "num_threads": 4, "batch_size": 4,
                "n_generated": len(sequences), "n_inherited": 0, "cache_use": "verification_only",
                "torch": torch.__version__, "transformers": importlib.metadata.version("transformers"),
                "elapsed_seconds": time.perf_counter()-started, "verification": check, "source_sha256": digest(Path(__file__))}
    return matrix, metadata


def features(directory: Path) -> dict:
    import numpy as np
    import pandas as pd
    from feature_extraction import extract_feature_matrix

    protocol_binding(directory)
    sequences = pd.read_csv(directory / "universe.csv").sequence.tolist()
    descriptors = extract_feature_matrix(sequences, "all").astype(np.float32)
    vectors, metadata = cpu_esm_embeddings(sequences, directory / "features")
    frozen = json.loads((ROOT / "results/bib_revision/background_esm_20260914_run2/embedding_metadata.json").read_text())
    for key in ("revision", "weights_sha256", "inherited_cache_sha256", "pooling", "dtype", "tf32"):
        if metadata[key] != frozen[key]:
            raise ValueError(f"New-source ESM representation differs from frozen fits: {key}")
    if not metadata["verification"]["passed"]:
        raise ValueError("Inherited ESM cache compatibility failed")
    target = directory / "features/features.npz"
    matrices = {"covariates": descriptors[:, [429, 424, 420]],
                "descriptors35": np.concatenate([descriptors[:, :20], descriptors[:, 420:435]], axis=1), "ESM": vectors}
    for name, matrix in matrices.items():
        if matrix.shape[0] != len(sequences) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid {name} feature matrix")
    np.savez_compressed(target, **matrices)
    receipt = {"protocol_sha256": digest(directory / "evaluation_protocol.json"), "universe_sha256": digest(directory / "universe.csv"),
               "features_sha256": digest(target), "feature_extractor_sha256": digest(ROOT / "code/feature_extraction.py"), "ESM": metadata}
    (directory / "features/receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def predict(directory: Path) -> dict:
    import importlib.metadata
    import platform
    import warnings
    import joblib
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits
    from sklearn.exceptions import InconsistentVersionWarning
    from bib_background_assay_transfer import validate_predictions

    protocol = protocol_binding(directory)
    receipt = json.loads((directory / "features/receipt.json").read_text())
    for key, relative in [("features_sha256", "features/features.npz"), ("universe_sha256", "universe.csv"), ("protocol_sha256", "evaluation_protocol.json")]:
        if receipt[key] != digest(directory / relative):
            raise ValueError(f"Feature receipt mismatch: {relative}")
    if receipt["feature_extractor_sha256"] != digest(ROOT / "code/feature_extraction.py"):
        raise ValueError("Feature extractor changed after generation")
    universe = pd.read_csv(directory / "universe.csv")
    with np.load(directory / "features/features.npz", allow_pickle=False) as archive:
        matrices = {name: archive[name] for name in archive.files}
    frames, used = [], {}
    for model_name in protocol["representations"]:
        folder = "background_esm_20260914_run2" if model_name == "ESM_LR" else "background_robustness_20260914"
        source_dir = ROOT / "results/bib_revision" / folder
        completion = json.loads((source_dir / "training_completion.json").read_text())
        used[(source_dir / "training_completion.json").relative_to(ROOT).as_posix()] = digest(source_dir / "training_completion.json")
        for seed in protocol["seeds"]:
            for policy in protocol["policies"]:
                relative = f"models/{seed}/{policy}/{model_name}/model.joblib"
                model_path = source_dir / relative
                model_digest = digest(model_path)
                if completion["output_sha256"][relative] != model_digest:
                    raise ValueError(f"Frozen model changed: {model_path}")
                with warnings.catch_warnings():
                    warnings.simplefilter("error", InconsistentVersionWarning)
                    estimator = joblib.load(model_path)
                classes = np.asarray(estimator.classes_)
                if set(classes.tolist()) != {0, 1} or len(classes) != 2:
                    raise ValueError("Unexpected binary model classes")
                with threadpool_limits(limits=4):
                    probabilities = estimator.predict_proba(matrices[model_name.rsplit("_", 1)[0]])[:, np.flatnonzero(classes == 1)[0]]
                frames.append(universe.assign(replicate_seed=seed, policy=policy, model=model_name, probability=probabilities))
                used[model_path.relative_to(ROOT).as_posix()] = model_digest
    predictions = pd.concat(frames, ignore_index=True)
    validate_predictions(predictions, universe)
    predictions.to_csv(directory / "probabilities.csv", index=False)
    receipt = {"status": "complete", "fitting_performed": False, "n_models": 120, "n_predictions": len(predictions),
               "protocol_sha256": digest(directory / "evaluation_protocol.json"), "feature_receipt_sha256": digest(directory / "features/receipt.json"),
               "runtime": {"python": platform.python_version(), **{name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]}},
               "predictions_sha256": digest(directory / "probabilities.csv"), "model_source_sha256": used}
    (directory / "prediction_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return {key: value for key, value in receipt.items() if key != "model_source_sha256"}


def evaluate(directory: Path) -> dict:
    import itertools
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score, roc_auc_score
    from bib_external_evaluation import censoring_labels
    from bib_background_assay_transfer import mean_paired_contrast, validate_predictions
    from bib_screening_utility import precision_at_k

    protocol = protocol_binding(directory)
    prediction_receipt = json.loads((directory / "prediction_receipt.json").read_text())
    if prediction_receipt["predictions_sha256"] != digest(directory / "probabilities.csv") or prediction_receipt["protocol_sha256"] != digest(directory / "evaluation_protocol.json"):
        raise ValueError("Prediction/protocol binding changed")
    predictions = pd.read_csv(directory / "probabilities.csv")
    universe = pd.read_csv(directory / "universe.csv")
    validate_predictions(predictions, universe)
    cohorts = pd.read_csv(directory / "cohorts.csv")
    alignment_receipt = json.loads((directory / "alignment_receipt.json").read_text())
    if digest(directory / "cohorts.csv") != alignment_receipt["cohorts_sha256"]:
        raise ValueError("Frozen aligned cohort changed")
    measurements = pd.read_csv(directory / "nagarajan2019_curated_measurements.csv", keep_default_na=False)
    eligible_measurements = measurements.loc[measurements.primary_species_eligible]
    measurements = eligible_measurements.merge(cohorts, on="sequence", validate="many_to_one")
    if len(measurements) != len(eligible_measurements):
        raise ValueError("Primary observations are missing from the aligned universe")
    indices = {(s, p, m): part.set_index("sequence").probability for (s, p, m), part in predictions.groupby(["replicate_seed", "policy", "model"])}
    summary, metrics, screening, stability, membership, influence = [], [], [], [], [], []
    for (species, strain), part in measurements.groupby(["species", "strain"]):
        for threshold in [16, 32, 64]:
            part = part.assign(label=censoring_labels(part.mic_value.to_numpy(), part.mic_relation.to_numpy(), threshold))
            if part.label.isna().any():
                raise ValueError("Unexpected ambiguous >128 observation below its bound")
            for filter_name in ["sequence70_disjoint", "exact_disjoint"]:
                selected = part.loc[part[filter_name]].copy()
                endpoint = {"study_id": "Nagarajan2019", "species": species, "strain": strain, "threshold_ug_mL": threshold,
                            "mic_unit": "ug/mL", "filter": filter_name}
                membership.extend([{**endpoint, "peptide_id": r.peptide_id, "sequence": r.sequence, "sequence_id": r.sequence_id,
                                    "component70": r.component70, "label": int(r.label), "design_phase": r.design_phase} for r in selected.itertuples()])
                phases = [("all_published", selected)] + list(selected.groupby("design_phase"))
                for phase, frame in phases:
                    labels = frame.label.to_numpy(dtype=int)
                    for model in protocol["representations"]:
                        arrays = {}
                        for policy in protocol["policies"]:
                            matrix = np.array([frame.sequence.map(indices[(seed, policy, model)]).to_numpy() for seed in protocol["seeds"]])
                            arrays[policy] = matrix
                            for seed, scores in zip(protocol["seeds"], matrix):
                                valid = len(np.unique(labels)) == 2
                                metrics.append({**endpoint, "design_phase": phase, "model": model, "policy": policy, "replicate_seed": seed,
                                                "n": len(labels), "n_positive": int(labels.sum()), "n_negative": int(len(labels)-labels.sum()),
                                                "AP": float(average_precision_score(labels, scores)) if valid else None,
                                                "AUROC": float(roc_auc_score(labels, scores)) if valid else None,
                                                "undefined_reason": "" if valid else "fewer_than_two_observed_classes"})
                        original, full = arrays["original_unmatched"], arrays["fully_matched"]
                        intervals = phase == "all_published" and model == "ESM_LR" and threshold == 32
                        for item in mean_paired_contrast(labels, original, full, frame.component70.to_numpy(), intervals):
                            summary.append({**endpoint, "design_phase": phase, "model": model, **item})
                        if phase != "all_published" or model != "ESM_LR" or threshold != 32 or filter_name != "sequence70_disjoint":
                            continue
                        # Descriptive influence over the same frozen component
                        # membership and the same ten paired fits.
                        for component in sorted(frame.component70.unique()):
                            keep = frame.component70.to_numpy() != component
                            for item in mean_paired_contrast(labels[keep], original[:, keep], full[:, keep], frame.component70.to_numpy()[keep], False):
                                influence.append({**endpoint, "omitted_component": int(component), **item})
                        for policy in ["original_unmatched", "fully_matched"]:
                            matrix = arrays[policy]
                            for budget in [10, 20]:
                                selections = []
                                for seed, scores in zip(protocol["seeds"], matrix):
                                    item = precision_at_k(labels, scores, frame.sequence_id.to_numpy(), budget)
                                    selections.append(set(item.pop("selected_ids")))
                                    screening.append({**endpoint, "model": model, "policy": policy, "replicate_seed": seed, **item})
                                for a, b in itertools.combinations(range(len(matrix)), 2):
                                    union = selections[a] | selections[b]
                                    stability.append({**endpoint, "model": model, "policy": policy, "requested_k": budget,
                                                      "seed_a": protocol["seeds"][a], "seed_b": protocol["seeds"][b],
                                                      "Jaccard": len(selections[a] & selections[b])/len(union) if union else None,
                                                      "Spearman": float(spearmanr(matrix[a], matrix[b]).statistic),
                                                      "is_exhaustive": budget >= len(labels), "pairs_are_independent": False})
    outputs = {"endpoint_summary": summary, "per_model_metrics": metrics, "screening_per_model": screening,
               "stability_pairs": stability, "endpoint_membership": membership, "component_influence": influence}
    for name, records in outputs.items():
        pd.DataFrame(records).to_csv(directory / f"{name}.csv", index=False)
    receipt = {"status": "complete", "study_id": "Nagarajan2019", "n_external_peptides": 20,
               "native_unit": "ug/mL", "mass_molar_pooling": False, "fitting_performed": False,
               "protocol_sha256": digest(directory / "evaluation_protocol.json"), "prediction_receipt_sha256": digest(directory / "prediction_receipt.json"),
               "cohorts_sha256": digest(directory / "cohorts.csv"), "code_sha256": digest(Path(__file__)),
               "files": {f"{name}.csv": digest(directory / f"{name}.csv") for name in outputs},
               "limitations": protocol["limitations"], "uncertainty": "pointwise conditional descriptive; not independent prospective replication"}
    (directory / "evaluation_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["curate", "align", "features", "predict", "evaluate"])
    parser.add_argument("--directory", type=Path, default=SOURCE)
    args = parser.parse_args()
    print(json.dumps({"curate": curate, "align": align, "features": features, "predict": predict, "evaluate": evaluate}[args.stage](args.directory), indent=2))


if __name__ == "__main__":
    main()
