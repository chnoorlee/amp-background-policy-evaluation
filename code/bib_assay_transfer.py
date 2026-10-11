"""Sealed transfer of frozen annotation-benchmark models to published MIC assays."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from bib_alignments import search
from bib_benchmark import (
    EDGE_COLUMNS, MODELS, POLICIES, ROOT, digest, load_edges,
    sequence_groups, versions, write_csv, write_json,
)
from bib_external_evaluation import (
    ESM_REVISION, common_cohorts, endpoint_scores, esm_embeddings,
    valid_sequence, validate_external_alignment_manifest, validate_feature_provenance,
)
from feature_extraction import extract_feature_matrix


RUN_ID = "edf5011484ac5a9b"
SOURCE = Path("data/bib_revision/external_extension_20260914")
OUTPUT = Path("results/bib_revision/assay_transfer_20260914")
PROTOCOL = Path("docs/bib_revision/research_extension_protocol_20260914.md")
DIMENSIONS = {"covariates": 3, "descriptors35": 35, "descriptors460": 460, "ESM": 1280}
THRESHOLDS = (16.0, 32.0, 64.0)
FILTERS = ("exact_disjoint", "sequence70_disjoint")
PRIMARY_SPECIES = {"Escherichia coli", "Staphylococcus aureus"}
REQUIRED_COLUMNS = (
    "study_id", "assay_id", "peptide_id", "sequence", "sequence_raw", "strain",
    "species", "mic_value", "mic_relation", "mic_unit", "mic_original", "medium",
    "cfu_per_ml", "modification", "sequence_source", "measurement_source",
    "publication_doi", "source_lab_overlap", "eligible", "exclusion_reason",
)
STAGES = ("prepare", "align", "predict", "evaluate")
STAGE_DIRS = {"prepare": "prepared", "align": "alignments", "predict": "predictions", "evaluate": "analysis"}
STAGE_REQUIRED = {
    "prepare": {"measurements.csv", "universe.csv", "universe.fasta", "features.npz", "feature_manifest.json",
                "embedding_plan.json", "embedding_cache_verification.json"},
    "align": {"training/edges.tsv", "training/manifest.json", "training/raw_alignments.tsv", "training/search.log",
              "external/edges.tsv", "external/manifest.json", "external/raw_alignments.tsv", "external/search.log", "cohorts.csv"},
    "predict": {"probabilities.csv"},
    "evaluate": {"endpoint_metrics.csv", "paired_component_contrasts.csv", "endpoint_membership.csv", "completion.json"},
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_path(root: Path, relative: str) -> Path:
    path = (root / relative.replace("\\", "/")).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Manifest path escapes its root: {relative}")
    return path


def verify_hashes(root: Path, expected: dict[str, str]) -> None:
    if not expected:
        raise ValueError("Empty file inventory")
    for relative, sha in expected.items():
        path = checked_path(root, relative)
        if not path.is_file() or digest(path) != sha:
            raise ValueError(f"Provenance file missing or changed: {relative}")


def inventory(root: Path, directory: Path) -> dict[str, str]:
    def fail(error: OSError) -> None:
        raise error

    files = {}
    for parent, directories, names in directory.walk(on_error=fail):
        # MMseqs2 scratch includes WSL links that Windows cannot stat.
        if parent.relative_to(root) in {Path("alignments/training"), Path("alignments/external")}:
            directories[:] = [name for name in directories if name != "tmp"]
        for name in names:
            path = parent / name
            files[path.relative_to(root).as_posix()] = digest(path)
    return dict(sorted(files.items()))


def source_inventory(root: Path) -> dict[str, str]:
    directory = root / SOURCE
    source_manifest = read_json(directory / "source_manifest.json")
    records = source_manifest if isinstance(source_manifest, list) else source_manifest["sources"]
    if not records or len({record["local_path"] for record in records}) != len(records):
        raise ValueError("Source inventory must contain distinct downloaded files")
    expected = {}
    for record in records:
        path = checked_path(root, record["local_path"])
        if not path.is_file():
            path = checked_path(directory, record["local_path"])
        expected[path.relative_to(root).as_posix()] = record["sha256"]
    verify_hashes(root, expected)
    raw_files = set(inventory(root, directory / "raw"))
    listed_raw = {checked_path(root, path).relative_to(root).as_posix()
                  for path in expected if checked_path(root, path).is_relative_to(directory / "raw")}
    if not raw_files or raw_files != listed_raw:
        raise ValueError("Source raw-file inventory is incomplete")
    curation = read_json(directory / "curation_manifest.json")
    curation_files = curation["files"]
    # Curation filenames can be repository relative or relative to their manifest.
    resolved = {}
    for relative, metadata in curation_files.items():
        if isinstance(metadata, dict):
            relative = metadata.get("path", relative)
        path = checked_path(root, relative)
        if not path.is_file():
            path = checked_path(directory, relative)
        resolved[path.relative_to(root).as_posix()] = metadata["sha256"] if isinstance(metadata, dict) else metadata
    if (SOURCE / "curated_measurements.csv").as_posix() not in resolved:
        raise ValueError("Curation inventory omits curated_measurements.csv")
    verify_hashes(root, resolved)
    return inventory(root, directory)


def frozen_inventory(root: Path) -> dict[str, str]:
    base = root / "results/bib_revision"
    run = base / "external/runs" / RUN_ID
    run_manifest = read_json(run / "manifest.json")
    if not str(run_manifest.get("fingerprint", "")).startswith(RUN_ID):
        raise ValueError("Frozen run fingerprint does not match the prescribed run")
    completion = read_json(run / "completion.json")
    if completion.get("models_completed") != 20 or completion.get("expected_models") != 20:
        raise ValueError("Frozen model run is incomplete")
    bound = {
        "code/bib_external_evaluation.py": run_manifest["runner_sha256"],
        "code/bib_benchmark.py": run_manifest["benchmark_runner_sha256"],
        "results/bib_revision/prepared/manifest.json": run_manifest["training_manifest_sha256"],
        "results/bib_revision/external/manifest.json": run_manifest["external_manifest_sha256"],
        "results/bib_revision/alignments/edges.tsv": run_manifest["internal_edges_sha256"],
        "results/bib_revision/alignments/manifest.json": run_manifest["internal_alignment_manifest_sha256"],
        "results/bib_revision/external/alignments/edges.tsv": run_manifest["external_edges_sha256"],
        "results/bib_revision/external/alignments/manifest.json": run_manifest["external_alignment_manifest_sha256"],
    }
    verify_hashes(root, bound)
    for kind in ("prepared", "external"):
        manifest = read_json(base / kind / "manifest.json")
        verify_hashes(base / kind, manifest["prepared_sha256"])
        for name, sha in manifest["prepared_sha256"].items():
            bound[(Path("results/bib_revision") / kind / name).as_posix()] = sha
        inputs = manifest.get("input_sha256", manifest.get("source_sha256", {}))
        verify_hashes(root, inputs)
        bound.update({path.replace("\\", "/"): sha for path, sha in inputs.items()})
    training = read_json(base / "prepared/manifest.json")
    if digest(root / "code/feature_extraction.py") != training["feature_extractor_sha256"]:
        raise ValueError("Frozen training feature extractor changed")
    expected_jobs = {(policy, model) for policy in POLICIES for model in MODELS}
    actual_jobs = {(path.parent.parent.name, path.parent.name) for path in (run / "models").glob("*/*/result.json")}
    if actual_jobs != expected_jobs:
        raise ValueError("Frozen model inventory is incomplete or has unexpected configurations")
    expected_model_files = set()
    for policy, model in sorted(expected_jobs):
        directory = run / "models" / policy / model
        record = read_json(directory / "result.json")
        if (record.get("policy"), record.get("model"), record.get("fingerprint")) != (policy, model, run_manifest["fingerprint"]):
            raise ValueError("Frozen model identity does not match its run")
        verify_hashes(directory, {"model.joblib": record["model_sha256"], "probabilities.csv": record["probabilities_sha256"]})
        for filename in ("model.joblib", "result.json", "probabilities.csv"):
            path = directory / filename
            expected_model_files.add(path.relative_to(root).as_posix())
            bound[path.relative_to(root).as_posix()] = digest(path)
    if set(inventory(root, run / "models")) != expected_model_files:
        raise ValueError("Unexpected or incomplete fitted-model file inventory")
    for path in (run / "manifest.json", run / "completion.json"):
        bound[path.relative_to(root).as_posix()] = digest(path)
    old_sources = root / "data/bib_revision/qmap/download_manifest.json"
    downloaded = {record["local_path"]: record["sha256"] for record in read_json(old_sources)}
    verify_hashes(root, downloaded)
    bound.update(downloaded)
    bound[old_sources.relative_to(root).as_posix()] = digest(old_sources)
    return bound


def current_provenance(root: Path) -> dict:
    files = frozen_inventory(root) | source_inventory(root)
    for relative in (PROTOCOL, Path("code/bib_assay_transfer.py"), Path("code/bib_alignments.py"), Path("code/feature_extraction.py")):
        files[relative.as_posix()] = digest(root / relative)
    runtime = versions() | {name: importlib.metadata.version(name) for name in ("joblib", "torch", "transformers")}
    recorded = read_json(root / "results/bib_revision/external/runs" / RUN_ID / "manifest.json")["runtime"]
    for name in ("numpy", "scikit-learn", "lightgbm", "scipy"):
        if name in recorded and runtime[name] != recorded[name]:
            raise ValueError(f"Frozen-model runtime mismatch for {name}: {runtime[name]} != {recorded[name]}")
    frozen_esm = read_json(root / "results/bib_revision/external/manifest.json")["ESM"]
    for name in ("torch", "transformers"):
        if name in frozen_esm and runtime[name] != frozen_esm[name]:
            raise ValueError(f"Frozen ESM runtime mismatch for {name}")
    return {"version": 1, "frozen_run": RUN_ID, "files": dict(sorted(files.items())), "runtime": runtime,
            "policies": list(POLICIES), "models": list(MODELS), "thresholds_uM": list(THRESHOLDS),
            "filters": list(FILTERS), "bootstrap_replicates": 2000, "bootstrap_seed": 42,
            "minimum_class_count": 5, "minimum_components": 5}


def establish_provenance(root: Path, output: Path, create: bool = False) -> dict:
    current = current_provenance(root)
    path = output / "provenance.json"
    if path.exists():
        if read_json(path) != current:
            raise ValueError("Sealed provenance changed; refusing resume")
    elif create:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output exists without its provenance seal")
        write_json(path, current)
    else:
        raise ValueError("Prepare and seal provenance before this operation")
    return current


def seal_stage(output: Path, stage: str, metadata: dict | None = None) -> dict:
    record = {"stage": stage, "status": "complete", "provenance_sha256": digest(output / "provenance.json"),
              "files": inventory(output, output / STAGE_DIRS[stage]), "metadata": metadata or {},
              "dependency_sha256": {name: digest(output / f"{name}.json") for name in STAGES[:STAGES.index(stage)]}}
    required = {(Path(STAGE_DIRS[stage]) / name).as_posix() for name in STAGE_REQUIRED[stage]}
    if not required.issubset(record["files"]):
        raise ValueError("Cannot seal an incomplete stage inventory")
    write_json(output / f"{stage}.json", record)
    return record


def verify_stage(output: Path, stage: str) -> dict:
    path = output / f"{stage}.json"
    if not path.exists():
        raise ValueError(f"Incomplete stage inventory: {stage}")
    record = read_json(path)
    if record.get("stage") != stage or record.get("status") != "complete":
        raise ValueError(f"Invalid stage record: {stage}")
    if record.get("provenance_sha256") != digest(output / "provenance.json"):
        raise ValueError(f"Stage provenance changed: {stage}")
    required = {(Path(STAGE_DIRS[stage]) / name).as_posix() for name in STAGE_REQUIRED[stage]}
    if not required.issubset(record["files"]):
        raise ValueError(f"Incomplete required stage inventory: {stage}")
    dependencies = {name: digest(output / f"{name}.json") for name in STAGES[:STAGES.index(stage)]}
    if record.get("dependency_sha256") != dependencies:
        raise ValueError(f"Stage dependency seal changed: {stage}")
    verify_hashes(output, record["files"])
    if inventory(output, output / STAGE_DIRS[stage]) != record["files"]:
        raise ValueError(f"Incomplete or changed stage inventory: {stage}")
    return record


def stage_ready(output: Path, stage: str) -> bool:
    index = STAGES.index(stage)
    for dependency in STAGES[:index]:
        verify_stage(output, dependency)
    if (output / f"{stage}.json").exists():
        verify_stage(output, stage)
        return True
    destination = output / STAGE_DIRS[stage]
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Unsealed partial {stage} output; refusing to reuse uncertain bytes")
    return False


def censoring_labels(values, relations, threshold: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    relations = np.asarray(relations, dtype=str)
    if (values.ndim != 1 or values.shape != relations.shape or not np.isfinite(values).all()
            or np.any(values <= 0) or not np.isfinite(threshold) or threshold <= 0
            or not np.isin(relations, ["=", ">", ">=", "<", "<="]).all()):
        raise ValueError("Invalid MIC values, threshold or censoring relations")
    labels = np.full(len(values), np.nan)
    exact = relations == "="
    labels[exact] = (values[exact] <= threshold).astype(int)
    labels[(relations == ">") & (values >= threshold)] = 0
    labels[(relations == ">=") & (values > threshold)] = 0
    labels[np.isin(relations, ["<", "<="]) & (values <= threshold)] = 1
    return labels


def validate_measurements(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing assay columns: {sorted(missing)}")
    frame = frame.copy().fillna("")
    admitted = frame.eligible.astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if admitted.isna().any():
        raise ValueError("Eligibility must be an explicit boolean")
    frame["eligible"] = admitted.astype(bool)
    if (frame.loc[~admitted, "exclusion_reason"].eq("").any()
            or frame.loc[admitted, "exclusion_reason"].ne("").any()):
        raise ValueError("Eligibility and exclusion reasons disagree")
    for column in ("study_id", "assay_id", "strain", "species"):
        if frame[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing endpoint identifier: {column}")
    eligible = frame.loc[admitted]
    for column in ("peptide_id", "sequence_raw", "sequence_source", "measurement_source", "publication_doi", "mic_original"):
        if eligible[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing eligible observation provenance: {column}")
    if not eligible.sequence.map(valid_sequence).all():
        raise ValueError("Eligible sequences must already be canonical uppercase 10-100mers")
    if not eligible.mic_unit.eq("uM").all():
        raise ValueError("Eligible MIC must have author-reported uM units")
    censoring_labels(eligible.mic_value.to_numpy(), eligible.mic_relation.to_numpy(), 32)
    key = ["study_id", "assay_id", "strain", "sequence"]
    if eligible.duplicated(key, keep=False).any():
        raise ValueError("Duplicate sequence/assay/strain observations or chemical conflicts require explicit reconciliation")
    for _, group in eligible.groupby(["study_id", "assay_id", "peptide_id"], sort=False):
        if group.sequence.nunique() != 1 or group.modification.nunique(dropna=False) != 1:
            raise ValueError("Conflicting chemical identity for the same peptide/assay")
    frame["mic_value"] = pd.to_numeric(frame.mic_value, errors="coerce")
    return frame


def load_measurements(root: Path) -> pd.DataFrame:
    new = pd.read_csv(root / SOURCE / "curated_measurements.csv", keep_default_na=False)
    old = pd.read_csv(root / "data/bib_revision/qmap/ampdiffusion_assay_panel.csv", keep_default_na=False)
    if old.sequence.nunique() != 44:
        raise ValueError("The original 44-peptide AMP-Diffusion panel changed")
    old = old.assign(study_id="AmpDiffusion2025", assay_id="Figure2A", peptide_id=old.source_ids,
                     sequence_raw=old.sequence, mic_original=old.mic_relation + old.mic_value.astype(str),
                     source_lab_overlap="overlap_with_QMAP; independence_not_established", eligible=True, exclusion_reason="")
    combined = pd.concat([old, new], ignore_index=True)
    combined = validate_measurements(combined)
    combined.insert(0, "measurement_id", [f"m{index:06d}" for index in range(len(combined))])
    return combined


def prepare(root: Path, output: Path, batch_size: int = 4) -> dict:
    establish_provenance(root, output, create=True)
    if stage_ready(output, "prepare"):
        return verify_stage(output, "prepare")
    measurements = load_measurements(root)
    sequences = sorted(set(measurements.loc[measurements.eligible, "sequence"]))
    universe = pd.DataFrame({"sequence_id": [f"x{index:05d}" for index in range(len(sequences))], "sequence": sequences})
    directory = output / "prepared"
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / "measurements.csv", measurements)
    write_csv(directory / "universe.csv", universe)
    (directory / "universe.fasta").write_text("".join(f">{row.sequence_id}\n{row.sequence}\n" for row in universe.itertuples()), encoding="ascii")
    descriptors = extract_feature_matrix(sequences, "all").astype(np.float32)
    features = {"covariates": descriptors[:, [429, 424, 420]],
                "descriptors35": np.concatenate([descriptors[:, :20], descriptors[:, 420:435]], axis=1),
                "descriptors460": descriptors}
    features["ESM"], esm = esm_embeddings(sequences, root, directory, batch_size)
    feature_manifest = {"feature_extractor_sha256": digest(root / "code/feature_extraction.py"), "ESM": esm,
                        "feature_dimensions": DIMENSIONS, "n_unique": len(sequences)}
    training = read_json(root / "results/bib_revision/prepared/manifest.json")
    validate_feature_provenance(feature_manifest, training, root / "code/feature_extraction.py", True)
    frozen_esm = read_json(root / "results/bib_revision/external/manifest.json")["ESM"]
    if esm["revision"] != ESM_REVISION or esm["weights_sha256"] != frozen_esm["weights_sha256"] or not esm["verification"]["passed"]:
        raise ValueError("External ESM revision, weights or cache verification differ from the frozen model representation")
    for name, matrix in features.items():
        if matrix.shape != (len(sequences), DIMENSIONS[name]) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid feature matrix: {name}")
    np.savez_compressed(directory / "features.npz", **features)
    write_json(directory / "feature_manifest.json", feature_manifest)
    establish_provenance(root, output)
    return seal_stage(output, "prepare", {"n_sequences": len(sequences), "n_measurements": len(measurements)})


def alignment_edges(path: Path, query_ids: set[str], target_ids: set[str], self_search: bool = False) -> pd.DataFrame:
    if path.stat().st_size == 0:
        if self_search:
            raise ValueError("External self search cannot be empty")
        return pd.DataFrame(columns=EDGE_COLUMNS)
    edges = load_edges(path, query_ids | target_ids)
    if not set(edges["query"]).issubset(query_ids) or not set(edges["target"]).issubset(target_ids):
        raise ValueError("Alignment direction or identifier universe is wrong")
    if self_search and set(edges.loc[edges["query"].eq(edges["target"]) & edges.fident.eq(1), "query"]) != query_ids:
        raise ValueError("External graph lacks expected self alignments")
    return edges


def align(root: Path, output: Path, threads: int = 4) -> dict:
    establish_provenance(root, output)
    if stage_ready(output, "align"):
        return verify_stage(output, "align")
    universe = pd.read_csv(output / "prepared/universe.csv")
    training = pd.read_csv(root / "results/bib_revision/prepared/universe.csv")
    query = output / "prepared/universe.fasta"
    training_fasta = root / "results/bib_revision/prepared/universe.fasta"
    directory = output / "alignments"
    for name, target in (("training", training_fasta), ("external", query)):
        search(query, target, directory / name, threads)
        validate_external_alignment_manifest(directory / name / "edges.tsv", query, target)
    edges = alignment_edges(directory / "training/edges.tsv", set(universe.sequence_id), set(training.sequence_id))
    self_edges = alignment_edges(directory / "external/edges.tsv", set(universe.sequence_id), set(universe.sequence_id), True)
    cohorts = common_cohorts(universe, training, edges)
    cohorts["component70"], _ = sequence_groups(universe.sequence_id.tolist(), self_edges, 0.7)
    write_csv(directory / "cohorts.csv", cohorts)
    establish_provenance(root, output)
    return seal_stage(output, "align", {"n_sequence_components": int(cohorts.component70.nunique()),
                                       "n_exact_disjoint": int(cohorts.exact_disjoint.sum()),
                                       "n_sequence70_disjoint": int(cohorts.sequence70_disjoint.sum())})


def validate_predictions(frame: pd.DataFrame, universe: pd.DataFrame) -> None:
    expected = {(policy, model) for policy in POLICIES for model in MODELS}
    actual = set(frame[["policy", "model"]].itertuples(index=False, name=None))
    if actual != expected or frame.duplicated(["sequence_id", "policy", "model"]).any():
        raise ValueError("Prediction inventory is incomplete or duplicated")
    reference = universe.set_index("sequence_id").sequence.to_dict()
    for _, part in frame.groupby(["policy", "model"]):
        if part.set_index("sequence_id").sequence.to_dict() != reference:
            raise ValueError("Policies do not share the identical complete sequence cohort")
    values = frame.probability.to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Invalid frozen-model probabilities")


def predict(root: Path, output: Path, threads: int = 4) -> dict:
    establish_provenance(root, output)
    if stage_ready(output, "predict"):
        return verify_stage(output, "predict")
    universe = pd.read_csv(output / "prepared/universe.csv")
    with np.load(output / "prepared/features.npz", allow_pickle=False) as archive:
        features = {name: archive[name] for name in archive.files}
    rows = []
    for policy in POLICIES:
        for name in MODELS:
            model_path = root / "results/bib_revision/external/runs" / RUN_ID / "models" / policy / name / "model.joblib"
            model = joblib.load(model_path)
            classes = np.asarray(model.classes_)
            if len(classes) != 2 or set(classes.tolist()) != {0, 1}:
                raise ValueError("Frozen model classes must be exactly 0 and 1")
            with threadpool_limits(limits=threads):
                probability = model.predict_proba(features[name.rsplit("_", 1)[0]])[:, np.flatnonzero(classes == 1)[0]]
            rows.append(universe.assign(probability=probability, policy=policy, model=name))
            print(f"Transferred {policy} {name}: {len(universe)} peptides", flush=True)
    probabilities = pd.concat(rows, ignore_index=True)
    validate_predictions(probabilities, universe)
    write_csv(output / "predictions/probabilities.csv", probabilities)
    establish_provenance(root, output)
    return seal_stage(output, "predict", {"models_completed": 20, "expected_models": 20, "fitting_performed": False})


def component_resample_indices(components: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    components = np.asarray(components)
    unique = np.unique(components)
    if not len(unique):
        return np.array([], dtype=int)
    draws = rng.choice(unique, size=len(unique), replace=True)
    # Concatenation deliberately retains every repeated component and its members.
    return np.concatenate([np.flatnonzero(components == component) for component in draws])


def paired_component_contrast(frame: pd.DataFrame, intervals: bool = True, replicates: int = 2000, seed: int = 42) -> list[dict]:
    if frame.sequence_id.duplicated().any():
        raise ValueError("Paired contrast requires one observation per sequence and endpoint")
    y = frame.label.to_numpy(dtype=int)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Paired contrast labels must be observed binary values")
    unmatched = frame.original_unmatched.to_numpy(dtype=float)
    matched = frame.fully_matched.to_numpy(dtype=float)
    if not np.isfinite(np.column_stack([unmatched, matched])).all():
        raise ValueError("Paired contrast has missing policy predictions")
    components = frame.component70.to_numpy()
    n_positive, n_negative, n_components = int(y.sum()), int(len(y) - y.sum()), len(np.unique(components))
    both = n_positive > 0 and n_negative > 0
    reason = ("exploratory_point_estimate_only" if not intervals else
              "fewer_than_five_observed_members_per_class" if min(n_positive, n_negative) < 5 else
              "fewer_than_five_sequence_components" if n_components < 5 else None)
    functions = {"AP": average_precision_score, "AUROC": roc_auc_score}
    draws = {metric: [] for metric in functions}
    if reason is None:
        rng = np.random.default_rng(seed)
        for _ in range(replicates):
            indices = component_resample_indices(components, rng)
            if np.unique(y[indices]).size != 2:
                continue
            for metric, function in functions.items():
                draws[metric].append(float(function(y[indices], matched[indices]) - function(y[indices], unmatched[indices])))
    records = []
    for metric, function in functions.items():
        limits = np.percentile(draws[metric], [2.5, 97.5]).tolist() if draws[metric] else [None, None]
        records.append({"metric": metric, "contrast": "fully_matched_minus_original_unmatched",
                        "estimate": float(function(y, matched) - function(y, unmatched)) if both else None,
                        "n": len(y), "n_positive": n_positive, "n_negative": n_negative, "n_components": n_components,
                        "lower95": limits[0], "upper95": limits[1], "valid_resamples": len(draws[metric]),
                        "requested_resamples": replicates if intervals else 0, "seed": seed,
                        "undefined_reason": None if both else "fewer_than_two_observed_classes",
                        "interval_reason": reason or (None if draws[metric] else "no_valid_two_class_resamples"),
                        "uncertainty_scope": "paired_sequence70_component_resampling_conditional_on_fitted_models_and_selected_source_study"})
    return records


def scores_with_reasons(frame: pd.DataFrame) -> dict:
    scores = endpoint_scores(frame)
    for name in ("AP", "AUROC", "F1", "MCC", "precision", "recall", "Brier"):
        scores[f"{name}_undefined_reason"] = None if scores.get(name) is not None else scores["undefined_reason"]
    for rank in (10, 20):
        scores[f"P_at_{rank}_undefined_reason"] = None if scores[f"P_at_{rank}"] is not None else f"fewer_than_{rank}_observations"
    scores["uncensored_Spearman_undefined_reason"] = (None if scores.get("uncensored_Spearman") is not None
                                                    else "fewer_than_three_uncensored_or_constant_MIC_or_probability")
    return scores


def endpoint_tables(measurements: pd.DataFrame, cohorts: pd.DataFrame, predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scores, contrasts, memberships = [], [], []
    indices = {(policy, model): part.set_index("sequence").probability
               for (policy, model), part in predictions.groupby(["policy", "model"])}
    keys = ["study_id", "assay_id", "species", "strain"]
    for group_key, source in measurements.groupby(keys, sort=True, dropna=False):
        endpoint = dict(zip(keys, group_key))
        eligible = source.loc[source.eligible].merge(cohorts, on="sequence", validate="many_to_one")
        if len(eligible) != int(source.eligible.sum()):
            raise ValueError("Eligible assay observations are missing from the prepared cohort")
        for threshold in THRESHOLDS:
            labeled = eligible.assign(label=censoring_labels(eligible.mic_value.to_numpy(), eligible.mic_relation.to_numpy(), threshold))
            known = labeled.loc[labeled.label.notna()].copy()
            known["label"] = known.label.astype(int)
            for filter_name in FILTERS:
                selected = known.loc[known[filter_name]].copy()
                descriptor = {**endpoint, "threshold_uM": threshold, "filter": filter_name}
                counts = {"n_reported": len(source), "n_source_eligible": len(eligible),
                          "n_source_excluded": int((~source.eligible).sum()),
                          "n_censoring_ambiguous": int(labeled.label.isna().sum()),
                          "n_observed_label": len(known), "n_overlap_excluded": len(known) - len(selected),
                          "n_exact_overlap_excluded": int(known.exact_overlap.sum()),
                          "n_direct70_additional_excluded": int((~known.exact_overlap & known.sequence70_neighbor).sum()) if filter_name == "sequence70_disjoint" else 0,
                          "n_total_excluded": len(source) - len(selected), "n_sequence_components": int(selected.component70.nunique())}
                for policy in POLICIES:
                    for model in MODELS:
                        scored = selected.assign(probability=selected.sequence.map(indices[(policy, model)]))
                        scores.append({**descriptor, **counts, "policy": policy, "model": model, **scores_with_reasons(scored)})
                for model in MODELS:
                    intervals = model == "ESM_LR" and endpoint["species"] in PRIMARY_SPECIES and threshold == 32
                    paired = selected.assign(original_unmatched=selected.sequence.map(indices[("original_unmatched", model)]),
                                             fully_matched=selected.sequence.map(indices[("fully_matched", model)]))
                    for record in paired_component_contrast(paired, intervals=intervals):
                        role = ("primary" if intervals and filter_name == "sequence70_disjoint" and record["metric"] == "AP"
                                else "sensitivity" if intervals else "exploratory")
                        contrasts.append({**descriptor, "model": model, "inference_role": role, **record})
                membership = source[["measurement_id", "sequence", "eligible", "exclusion_reason"]].merge(
                    labeled[["measurement_id", "label", "sequence_id", "component70", "exact_overlap", "sequence70_neighbor", filter_name]],
                    on="measurement_id", how="left", validate="one_to_one")
                membership["included"] = membership.eligible & membership.label.notna() & membership[filter_name].fillna(False).astype(bool)
                membership["analysis_exclusion_reason"] = np.select(
                    [~membership.eligible, membership.label.isna(), membership.exact_overlap.fillna(False).astype(bool),
                     ~membership[filter_name].fillna(False).astype(bool)],
                    ["source_ineligible", "censoring_ambiguous", "exact_training_overlap", "direct_sequence70_training_neighbor"], default="")
                for key, value in descriptor.items():
                    membership[key] = value
                memberships.append(membership.drop(columns=[filter_name]))
    return pd.DataFrame(scores), pd.DataFrame(contrasts), pd.concat(memberships, ignore_index=True)


def evaluate(root: Path, output: Path) -> dict:
    establish_provenance(root, output)
    if stage_ready(output, "evaluate"):
        return verify_stage(output, "evaluate")
    measurements = pd.read_csv(output / "prepared/measurements.csv", keep_default_na=False)
    measurements = validate_measurements(measurements)
    cohorts = pd.read_csv(output / "alignments/cohorts.csv")
    predictions = pd.read_csv(output / "predictions/probabilities.csv")
    validate_predictions(predictions, pd.read_csv(output / "prepared/universe.csv"))
    metrics_frame, contrast_frame, memberships = endpoint_tables(measurements, cohorts, predictions)
    expected = measurements.groupby(["study_id", "assay_id", "species", "strain"]).ngroups * 3 * 2 * 20
    if len(metrics_frame) != expected:
        raise ValueError("Endpoint metric inventory is incomplete")
    directory = output / "analysis"
    write_csv(directory / "endpoint_metrics.csv", metrics_frame)
    write_csv(directory / "paired_component_contrasts.csv", contrast_frame)
    write_csv(directory / "endpoint_membership.csv", memberships)
    write_json(directory / "completion.json", {"models_completed": 20, "expected_models": 20,
               "n_endpoint_metrics": len(metrics_frame), "expected_endpoint_metrics": expected,
               "n_studies": int(measurements.study_id.nunique()), "fitting_performed": False,
               "clinical_breakpoints": False, "independent_laboratory_replication_established": False,
               "limitations": ["Selected published peptides and available source studies", "Unrecorded historical and pretraining overlap",
                               "Annotations do not establish inactivity", "Intervals condition on frozen fitted models",
                               "Direct-neighbor exclusion does not establish evolutionary independence",
                               "Strains within a study are not independent study replications"]})
    establish_provenance(root, output)
    return seal_stage(output, "evaluate", {"n_endpoint_metrics": len(metrics_frame)})


def verify(root: Path, output: Path) -> dict:
    establish_provenance(root, output)
    expected_files = {"provenance.json"}
    for stage in STAGES:
        record = verify_stage(output, stage)
        expected_files.add(f"{stage}.json")
        expected_files.update(record["files"])
    if set(inventory(output, output)) != expected_files:
        raise ValueError("Completed output inventory has missing or unexpected files")
    probabilities = pd.read_csv(output / "predictions/probabilities.csv")
    validate_predictions(probabilities, pd.read_csv(output / "prepared/universe.csv"))
    metrics_frame = pd.read_csv(output / "analysis/endpoint_metrics.csv")
    measurements = validate_measurements(pd.read_csv(output / "prepared/measurements.csv", keep_default_na=False))
    endpoint_keys = ["study_id", "assay_id", "species", "strain"]
    expected = {(str(row.study_id), str(row.assay_id), str(row.species), str(row.strain), threshold, filter_name, policy, model)
                for row in measurements[endpoint_keys].drop_duplicates().itertuples(index=False)
                for threshold in THRESHOLDS for filter_name in FILTERS for policy in POLICIES for model in MODELS}
    actual = set(metrics_frame[endpoint_keys + ["threshold_uM", "filter", "policy", "model"]].itertuples(index=False, name=None))
    if actual != expected or len(actual) != len(metrics_frame):
        raise ValueError("Completed endpoint/model inventory is incomplete or duplicated")
    return {"status": "verified", "frozen_models": 20, "endpoint_metrics": len(metrics_frame),
            "provenance_sha256": digest(output / "provenance.json"), "publication_readiness_claimed": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=[*STAGES, "verify"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output or root / OUTPUT).resolve()
    if output != (root / OUTPUT).resolve():
        parser.error(f"This frozen extension writes only to {root / OUTPUT}")
    if args.threads < 1 or args.batch_size < 1:
        parser.error("Threads and batch size must be positive")
    if args.command == "prepare":
        result = prepare(root, output, args.batch_size)
    elif args.command in {"align", "predict"}:
        result = globals()[args.command](root, output, args.threads)
    else:
        result = globals()[args.command](root, output)
    print(json.dumps(result.get("metadata", result), indent=2))


if __name__ == "__main__":
    main()
