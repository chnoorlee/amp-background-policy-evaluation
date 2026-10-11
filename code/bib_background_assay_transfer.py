"""Assay transfer and paired construction sensitivity of 120 frozen models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import bib_assay_transfer as assay
import bib_background_esm as esm
import bib_background_robustness as background
from bib_benchmark import digest, sequence_groups, write_csv, write_json


ROOT = assay.ROOT
OUTPUT = Path("results/bib_revision/background_assay_transfer_20260914")
BACKGROUND = Path("results/bib_revision/background_robustness_20260914")
ESM_OUTPUT = Path("results/bib_revision/background_esm_20260914_run2")
PROTOCOL = Path("docs/bib_revision/background_assay_transfer_protocol_20260914.md")
MODELS = ("covariates_LR", "descriptors35_LR", "ESM_LR")
SEEDS = tuple(range(1042, 1052))
STAGES = ("prepare", "align", "predict", "evaluate")
DIRECTORIES = {"prepare": "prepared", "align": "alignments", "predict": "predictions", "evaluate": "analysis"}
REQUIRED = {
    "prepare": {"external_input_binding.json"},
    "align": {"training/edges.tsv", "training/raw_alignments.tsv", "training/manifest.json", "training/search.log", "cohorts.csv"},
    "predict": {"probabilities.csv"},
    "evaluate": {"endpoint_metrics.csv", "individual_contrasts.csv", "construction_summary.csv", "endpoint_membership.csv", "completion.json"},
}
ENDPOINT_KEYS = ["study_id", "assay_id", "species", "strain"]


def frozen_input_inventory(root: Path) -> dict[str, str]:
    original = root / assay.OUTPUT
    assay.establish_provenance(root, original)
    for stage in ("prepare", "align"):
        assay.verify_stage(original, stage)
    bg_output, esm_output = root / BACKGROUND, root / ESM_OUTPUT
    for path in (bg_output / "training_completion.json", esm_output / "training_completion.json"):
        if not path.is_file():
            raise ValueError("Both complete fitted-model inventories must exist before transfer")
    bg_receipt = background.verified_training(root, bg_output)
    esm_receipt = esm.verify_training(root, bg_output, esm_output)
    if bg_receipt["n_models"] != 80 or esm_receipt["n_models"] != 40:
        raise ValueError("Repeated-background inventory must contain exactly 120 frozen models")
    files = {}
    for stage in ("prepare", "align"):
        record = assay.read_json(original / f"{stage}.json")
        files.update({(assay.OUTPUT / relative).as_posix(): sha for relative, sha in record["files"].items()})
    files.update(assay.read_json(original / "provenance.json")["files"])
    for relative in ("provenance.json", "prepare.json", "align.json"):
        files[(assay.OUTPUT / relative).as_posix()] = digest(original / relative)
    for directory, records in (
        (bg_output, ["protocol.json", "prepared.json", "alignment_preflight.json", "training_manifest.json", "training_completion.json"]),
        (esm_output, ["protocol.json", "features_receipt.json", "training_completion.json"]),
    ):
        for name in records:
            path = directory / name
            record = assay.read_json(path)
            files[path.relative_to(root).as_posix()] = digest(path)
            for relative, sha in record.get("output_sha256", {}).items():
                files[(directory / relative).relative_to(root).as_posix()] = sha
    external_esm = assay.read_json(original / "prepared/feature_manifest.json")["ESM"]
    trained_esm = assay.read_json(esm_output / "embedding_metadata.json")
    for key in ("revision", "weights_sha256", "inherited_cache_sha256", "pooling", "dtype", "tf32"):
        if external_esm.get(key) != trained_esm.get(key):
            raise ValueError(f"External and repeated-training ESM representations disagree: {key}")
    if not external_esm["verification"]["passed"] or not trained_esm["verification"]["passed"]:
        raise ValueError("External or repeated-training ESM cache compatibility failed")
    for relative in (PROTOCOL, Path("code/bib_background_assay_transfer.py"), Path("code/bib_background_esm.py"),
                     Path(".tools/linux/mmseqs2/usr/bin/mmseqs-avx2")):
        files[relative.as_posix()] = digest(root / relative)
    assay.verify_hashes(root, files)
    return dict(sorted(files.items()))


def binding(root: Path, output: Path, create: bool = False) -> dict:
    current = {"version": 1, "files": frozen_input_inventory(root), "models": list(MODELS),
               "seeds": list(SEEDS), "policies": list(assay.POLICIES), "n_models": 120,
               "thresholds_uM": list(assay.THRESHOLDS), "filters": list(assay.FILTERS),
               "bootstrap_replicates": 2000, "bootstrap_seed": 42, "minimum_class_count": 5, "minimum_components": 5}
    path = output / "provenance.json"
    if path.exists():
        if assay.read_json(path) != current:
            raise ValueError("Repeated-background assay provenance changed; refusing resume")
    elif create:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Existing output lacks its provenance seal")
        write_json(path, current)
    else:
        raise ValueError("Prepare the complete frozen transfer binding first")
    return current


def verify_stage(output: Path, stage: str) -> dict:
    path = output / f"{stage}.json"
    if not path.is_file():
        raise ValueError(f"Missing completed stage: {stage}")
    record = assay.read_json(path)
    required = {(Path(DIRECTORIES[stage]) / name).as_posix() for name in REQUIRED[stage]}
    dependencies = {name: digest(output / f"{name}.json") for name in STAGES[:STAGES.index(stage)]}
    if (record.get("stage") != stage or record.get("status") != "complete"
            or record.get("provenance_sha256") != digest(output / "provenance.json")
            or record.get("dependencies_sha256") != dependencies
            or not required.issubset(record.get("files", {}))):
        raise ValueError(f"Changed or incomplete stage binding: {stage}")
    assay.verify_hashes(output, record["files"])
    if assay.inventory(output, output / DIRECTORIES[stage]) != record["files"]:
        raise ValueError(f"Changed stage file inventory: {stage}")
    return record


def seal_stage(output: Path, stage: str, metadata: dict) -> dict:
    record = {"stage": stage, "status": "complete", "provenance_sha256": digest(output / "provenance.json"),
              "dependencies_sha256": {name: digest(output / f"{name}.json") for name in STAGES[:STAGES.index(stage)]},
              "files": assay.inventory(output, output / DIRECTORIES[stage]), "metadata": metadata}
    required = {(Path(DIRECTORIES[stage]) / name).as_posix() for name in REQUIRED[stage]}
    if not required.issubset(record["files"]):
        raise ValueError("Cannot seal an incomplete stage inventory")
    write_json(output / f"{stage}.json", record)
    return record


def ready(output: Path, stage: str) -> bool:
    for dependency in STAGES[:STAGES.index(stage)]:
        verify_stage(output, dependency)
    if (output / f"{stage}.json").exists():
        verify_stage(output, stage)
        return True
    directory = output / DIRECTORIES[stage]
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Unsealed partial {stage} output cannot be reused")
    return False


def prepare(root: Path, output: Path) -> dict:
    binding(root, output, create=True)
    if ready(output, "prepare"):
        return verify_stage(output, "prepare")
    original = root / assay.OUTPUT
    inherited = {name: digest(original / "prepared" / name)
                 for name in ("universe.csv", "universe.fasta", "measurements.csv", "features.npz", "feature_manifest.json")}
    write_json(output / "prepared/external_input_binding.json", {"source_directory": assay.OUTPUT.as_posix(), "files": inherited,
               "external_graph_sha256": digest(original / "alignments/external/edges.tsv"), "feature_recomputation": False})
    binding(root, output)
    return seal_stage(output, "prepare", {"frozen_models": 120, "external_features_reused": True})


def align(root: Path, output: Path) -> dict:
    binding(root, output)
    if ready(output, "align"):
        return verify_stage(output, "align")
    original = root / assay.OUTPUT
    universe = pd.read_csv(original / "prepared/universe.csv")
    training = pd.read_csv(root / BACKGROUND / "prepared/universe.csv")
    query, target = original / "prepared/universe.fasta", root / BACKGROUND / "prepared/universe.fasta"
    directory = output / "alignments"
    manifest = assay.search(query, target, directory / "training", threads=4)
    assay.validate_external_alignment_manifest(directory / "training/edges.tsv", query, target)
    if manifest["raw_sha256"] != digest(directory / "training/raw_alignments.tsv"):
        raise ValueError("External-to-background raw alignments changed")
    edges = assay.alignment_edges(directory / "training/edges.tsv", set(universe.sequence_id), set(training.sequence_id))
    external_edges = assay.alignment_edges(original / "alignments/external/edges.tsv", set(universe.sequence_id), set(universe.sequence_id), True)
    cohorts = assay.common_cohorts(universe, training, edges)
    cohorts["component70"], _ = sequence_groups(universe.sequence_id.tolist(), external_edges, 0.7)
    write_csv(directory / "cohorts.csv", cohorts)
    binding(root, output)
    return seal_stage(output, "align", {"training_union_size": len(training), "external_universe_size": len(universe),
                                       "exact_disjoint": int(cohorts.exact_disjoint.sum()),
                                       "sequence70_disjoint": int(cohorts.sequence70_disjoint.sum())})


def validate_predictions(frame: pd.DataFrame, universe: pd.DataFrame) -> None:
    keys = ["replicate_seed", "policy", "model"]
    expected = {(seed, policy, model) for seed in SEEDS for policy in assay.POLICIES for model in MODELS}
    if set(frame[keys].itertuples(index=False, name=None)) != expected or frame.duplicated(keys + ["sequence_id"]).any():
        raise ValueError("Prediction inventory must contain exactly 120 distinct model configurations")
    reference = universe.set_index("sequence_id").sequence.to_dict()
    for _, part in frame.groupby(keys):
        if part.set_index("sequence_id").sequence.to_dict() != reference:
            raise ValueError("Every frozen model requires the same complete external sequence cohort")
    values = frame.probability.to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")


def predict(root: Path, output: Path) -> dict:
    binding(root, output)
    if ready(output, "predict"):
        return verify_stage(output, "predict")
    original = root / assay.OUTPUT
    universe = pd.read_csv(original / "prepared/universe.csv")
    with np.load(original / "prepared/features.npz", allow_pickle=False) as archive:
        features = {name: archive[name] for name in archive.files}
    for name, dimension in assay.DIMENSIONS.items():
        if features[name].shape != (len(universe), dimension) or features[name].dtype != np.float32 or not np.isfinite(features[name]).all():
            raise ValueError("Inherited external features have invalid shape, dtype or values")
    frames = []
    for seed in SEEDS:
        for policy in assay.POLICIES:
            for model_name in MODELS:
                source = root / (ESM_OUTPUT if model_name == "ESM_LR" else BACKGROUND)
                estimator = joblib.load(source / f"models/{seed}/{policy}/{model_name}/model.joblib")
                classes = np.asarray(estimator.classes_)
                if len(classes) != 2 or set(classes.tolist()) != {0, 1}:
                    raise ValueError("Frozen model classes must be exactly 0 and 1")
                with threadpool_limits(limits=4):
                    probability = estimator.predict_proba(features[model_name.rsplit("_", 1)[0]])[:, np.flatnonzero(classes == 1)[0]]
                frames.append(universe.assign(replicate_seed=seed, policy=policy, model=model_name, probability=probability))
        print(f"Transferred all 12 frozen configurations for replicate {seed}", flush=True)
    probabilities = pd.concat(frames, ignore_index=True)
    validate_predictions(probabilities, universe)
    write_csv(output / "predictions/probabilities.csv", probabilities)
    binding(root, output)
    return seal_stage(output, "predict", {"models_completed": 120, "expected_models": 120, "fitting_performed": False})


def weighted_rank_metrics(labels: np.ndarray, probability: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
    """Compute AP/AUROC for many weighted resamples, pooling equal-score ties."""
    labels, probability, weights = np.asarray(labels), np.asarray(probability, dtype=float), np.asarray(weights, dtype=float)
    if (labels.ndim != 1 or probability.shape != labels.shape or weights.ndim != 2 or weights.shape[1] != len(labels)
            or not np.isin(labels, [0, 1]).all() or not np.isfinite(probability).all()
            or not np.isfinite(weights).all() or (weights < 0).any()):
        raise ValueError("Invalid weighted-ranking inputs")
    if not len(labels):
        return {name: np.full(len(weights), np.nan) for name in ("AP", "AUROC")}
    order = np.argsort(-probability, kind="stable")
    endpoints = np.r_[np.flatnonzero(np.diff(probability[order]) != 0), len(labels) - 1]
    cumulative_positive = np.cumsum(weights[:, order] * labels[order], axis=1)[:, endpoints]
    cumulative_negative = np.cumsum(weights[:, order] * (1 - labels[order]), axis=1)[:, endpoints]
    group_positive = np.diff(cumulative_positive, axis=1, prepend=0)
    group_negative = np.diff(cumulative_negative, axis=1, prepend=0)
    positive, negative = cumulative_positive[:, -1], cumulative_negative[:, -1]
    total = cumulative_positive + cumulative_negative
    precision = np.divide(cumulative_positive, total, out=np.zeros_like(total), where=total > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ap = (group_positive * precision).sum(axis=1) / positive
        auc = (group_positive * (negative[:, None] - cumulative_negative + 0.5 * group_negative)).sum(axis=1) / (positive * negative)
    valid = (positive > 0) & (negative > 0)
    return {"AP": np.where(valid, ap, np.nan), "AUROC": np.where(valid, auc, np.nan)}


def mean_paired_contrast(labels: np.ndarray, unmatched: np.ndarray, matched: np.ndarray, components: np.ndarray,
                         intervals: bool, replicates: int = 2000, seed: int = 42) -> list[dict]:
    labels, unmatched, matched, components = map(np.asarray, (labels, unmatched, matched, components))
    if (unmatched.shape != (len(SEEDS), len(labels)) or matched.shape != unmatched.shape
            or components.shape != labels.shape or pd.isna(components).any()):
        raise ValueError("Exactly ten aligned fitted policy pairs and nonmissing components are required")
    observed_weights = np.ones((1, len(labels)))
    point = {name: [] for name in ("AP", "AUROC")}
    for original, full in zip(unmatched, matched):
        original_scores = weighted_rank_metrics(labels, original, observed_weights)
        full_scores = weighted_rank_metrics(labels, full, observed_weights)
        for name in point:
            point[name].append(float(full_scores[name][0] - original_scores[name][0]))
    positive, negative = int(labels.sum()), int(len(labels) - labels.sum())
    unique, component_index = np.unique(components, return_inverse=True)
    reason = ("exploratory_point_estimate_only" if not intervals else
              "fewer_than_five_observed_members_per_class" if min(positive, negative) < 5 else
              "fewer_than_five_sequence_components" if len(unique) < 5 else None)
    sampled = {name: np.empty((0,), dtype=float) for name in point}
    if reason is None:
        rng = np.random.default_rng(seed)
        multiplicities = np.zeros((replicates, len(unique)), dtype=np.int64)
        for draw in range(replicates):
            multiplicities[draw] = np.bincount(rng.choice(len(unique), size=len(unique), replace=True), minlength=len(unique))
        weights = multiplicities[:, component_index]
        differences = {name: np.zeros((replicates,), dtype=float) for name in point}
        for original, full in zip(unmatched, matched):
            original_scores = weighted_rank_metrics(labels, original, weights)
            full_scores = weighted_rank_metrics(labels, full, weights)
            for name in point:
                differences[name] += (full_scores[name] - original_scores[name]) / len(SEEDS)
        sampled = {name: values[np.isfinite(values)] for name, values in differences.items()}
    records = []
    for name, estimates in point.items():
        values = np.asarray(estimates)
        finite = np.isfinite(values)
        defined = finite.all()
        limits = np.percentile(sampled[name], [2.5, 97.5]).tolist() if len(sampled[name]) else [None, None]
        records.append({"metric": name, "contrast": "fully_matched_minus_original_unmatched", "n_fitted_pairs": 10,
                        "n_defined_pairs": int(finite.sum()), "mean": float(values.mean()) if defined else None,
                        "median": float(np.median(values)) if defined else None,
                        "minimum": float(values.min()) if defined else None, "maximum": float(values.max()) if defined else None,
                        "n_positive_contrasts": int((values[finite] > 0).sum()), "n_negative_contrasts": int((values[finite] < 0).sum()),
                        "n_zero_contrasts": int((values[finite] == 0).sum()), "n": len(labels),
                        "n_positive": positive, "n_negative": negative, "n_components": len(unique),
                        "lower95": limits[0], "upper95": limits[1], "valid_resamples": len(sampled[name]),
                        "requested_resamples": replicates if intervals else 0, "seed": seed,
                        "undefined_reason": None if defined else "fewer_than_two_observed_classes",
                        "interval_reason": reason or (None if len(sampled[name]) else "no_valid_two_class_resamples"),
                        "uncertainty_scope": "external_sequence70_component_sampling_conditional_on_ten_fitted_constructions_and_selected_study"})
    return records


def endpoint_tables(measurements: pd.DataFrame, cohorts: pd.DataFrame, predictions: pd.DataFrame):
    metrics, individual, summaries, memberships = [], [], [], []
    indices = {(seed, policy, model): part.set_index("sequence").probability
               for (seed, policy, model), part in predictions.groupby(["replicate_seed", "policy", "model"])}
    for key, source in measurements.groupby(ENDPOINT_KEYS, sort=True, dropna=False):
        endpoint = dict(zip(ENDPOINT_KEYS, key))
        eligible = source.loc[source.eligible].merge(cohorts, on="sequence", validate="many_to_one")
        if len(eligible) != int(source.eligible.sum()):
            raise ValueError("Eligible observations are missing from the common external universe")
        for threshold in assay.THRESHOLDS:
            labeled = eligible.assign(label=assay.censoring_labels(eligible.mic_value.to_numpy(), eligible.mic_relation.to_numpy(), threshold))
            known = labeled.loc[labeled.label.notna()].copy()
            known["label"] = known.label.astype(int)
            for filter_name in assay.FILTERS:
                selected = known.loc[known[filter_name]].copy()
                descriptor = {**endpoint, "threshold_uM": threshold, "filter": filter_name}
                counts = {"n_reported": len(source), "n_source_eligible": len(eligible), "n_source_excluded": int((~source.eligible).sum()),
                          "n_censoring_ambiguous": int(labeled.label.isna().sum()), "n_observed_label": len(known),
                          "n_overlap_excluded": len(known) - len(selected), "n_exact_overlap_excluded": int(known.exact_overlap.sum()),
                          "n_direct70_additional_excluded": int((~known.exact_overlap & known.sequence70_neighbor).sum()) if filter_name == "sequence70_disjoint" else 0,
                          "n_total_excluded": len(source) - len(selected), "n_sequence_components": int(selected.component70.nunique())}
                for model in MODELS:
                    matched, unmatched = [], []
                    for seed in SEEDS:
                        for policy in assay.POLICIES:
                            scored = selected.assign(probability=selected.sequence.map(indices[(seed, policy, model)]))
                            metrics.append({**descriptor, **counts, "replicate_seed": seed, "model": model, "policy": policy,
                                            **assay.scores_with_reasons(scored)})
                        paired = selected.assign(original_unmatched=selected.sequence.map(indices[(seed, "original_unmatched", model)]),
                                                 fully_matched=selected.sequence.map(indices[(seed, "fully_matched", model)]))
                        for record in assay.paired_component_contrast(paired, intervals=False):
                            individual.append({**descriptor, "replicate_seed": seed, "model": model, **record})
                        unmatched.append(paired.original_unmatched.to_numpy(dtype=float))
                        matched.append(paired.fully_matched.to_numpy(dtype=float))
                    intervals = model == "ESM_LR" and threshold == 32 and endpoint["species"] in assay.PRIMARY_SPECIES
                    for record in mean_paired_contrast(selected.label.to_numpy(dtype=int), np.asarray(unmatched), np.asarray(matched),
                                                       selected.component70.to_numpy(), intervals):
                        role = ("primary" if intervals and filter_name == "sequence70_disjoint" and record["metric"] == "AP"
                                else "sensitivity" if intervals else "exploratory")
                        summaries.append({**descriptor, "model": model, "inference_role": role, **record})
                membership = source[["measurement_id", "sequence", "eligible", "exclusion_reason"]].merge(
                    labeled[["measurement_id", "label", "sequence_id", "component70", "exact_overlap", "sequence70_neighbor", filter_name]],
                    on="measurement_id", how="left", validate="one_to_one")
                membership["included"] = membership.eligible & membership.label.notna() & membership[filter_name].fillna(False).astype(bool)
                membership["analysis_exclusion_reason"] = np.select(
                    [~membership.eligible, membership.label.isna(), membership.exact_overlap.fillna(False).astype(bool),
                     ~membership[filter_name].fillna(False).astype(bool)],
                    ["source_ineligible", "censoring_ambiguous", "exact_training_overlap", "direct_sequence70_training_neighbor"], default="")
                for field, value in descriptor.items():
                    membership[field] = value
                memberships.append(membership.drop(columns=[filter_name]))
    return pd.DataFrame(metrics), pd.DataFrame(individual), pd.DataFrame(summaries), pd.concat(memberships, ignore_index=True)


def evaluate(root: Path, output: Path) -> dict:
    binding(root, output)
    if ready(output, "evaluate"):
        return verify_stage(output, "evaluate")
    original = root / assay.OUTPUT
    measurements = assay.validate_measurements(pd.read_csv(original / "prepared/measurements.csv", keep_default_na=False))
    cohorts = pd.read_csv(output / "alignments/cohorts.csv")
    predictions = pd.read_csv(output / "predictions/probabilities.csv")
    validate_predictions(predictions, pd.read_csv(original / "prepared/universe.csv"))
    metrics, individual, summaries, memberships = endpoint_tables(measurements, cohorts, predictions)
    endpoint_count = measurements.groupby(ENDPOINT_KEYS).ngroups * 3 * 2
    if len(metrics) != endpoint_count * 120 or len(individual) != endpoint_count * 60 or len(summaries) != endpoint_count * 6:
        raise ValueError("Endpoint or construction-contrast inventory is incomplete")
    directory = output / "analysis"
    for name, frame in (("endpoint_metrics", metrics), ("individual_contrasts", individual),
                        ("construction_summary", summaries), ("endpoint_membership", memberships)):
        write_csv(directory / f"{name}.csv", frame)
    completion = {"models_completed": 120, "expected_models": 120, "n_endpoint_metrics": len(metrics),
                  "n_individual_contrasts": len(individual), "n_construction_summaries": len(summaries),
                  "n_studies": int(measurements.study_id.nunique()), "bootstrap_replicates": 2000, "bootstrap_seed": 42,
                  "fitting_performed": False, "independent_biological_replicates": False,
                  "comparability": "Compare models only within identical common filtered cohorts; original20 experiment has a different training union",
                  "uncertainty": "Conditional on ten fixed fitted constructions and selected source studies; no cross-study pooling",
                  "publication_readiness_claimed": False}
    write_json(directory / "completion.json", completion)
    binding(root, output)
    return seal_stage(output, "evaluate", completion)


def verify(root: Path, output: Path) -> dict:
    binding(root, output)
    files = {"provenance.json"}
    for stage in STAGES:
        record = verify_stage(output, stage)
        files.add(f"{stage}.json")
        files.update(record["files"])
    if set(assay.inventory(output, output)) != files:
        raise ValueError("Complete transfer output contains unexpected or missing files")
    universe = pd.read_csv(root / assay.OUTPUT / "prepared/universe.csv")
    validate_predictions(pd.read_csv(output / "predictions/probabilities.csv"), universe)
    measurements = assay.validate_measurements(pd.read_csv(root / assay.OUTPUT / "prepared/measurements.csv", keep_default_na=False))
    base_keys = {tuple(row) + (threshold, filter_name)
                 for row in measurements[ENDPOINT_KEYS].drop_duplicates().itertuples(index=False, name=None)
                 for threshold in assay.THRESHOLDS for filter_name in assay.FILTERS}
    columns = ENDPOINT_KEYS + ["threshold_uM", "filter"]
    inventories = {
        "endpoint_metrics": (columns + ["replicate_seed", "policy", "model"],
                             {key + (seed, policy, model) for key in base_keys for seed in SEEDS for policy in assay.POLICIES for model in MODELS}),
        "individual_contrasts": (columns + ["replicate_seed", "model", "metric"],
                                 {key + (seed, model, metric) for key in base_keys for seed in SEEDS for model in MODELS for metric in ("AP", "AUROC")}),
        "construction_summary": (columns + ["model", "metric"],
                                 {key + (model, metric) for key in base_keys for model in MODELS for metric in ("AP", "AUROC")}),
    }
    for name, (keys, expected) in inventories.items():
        frame = pd.read_csv(output / "analysis" / f"{name}.csv")
        if set(frame[keys].itertuples(index=False, name=None)) != expected or len(frame) != len(expected):
            raise ValueError(f"Incomplete or duplicated result inventory: {name}")
    return {"status": "verified", "frozen_models": 120, "endpoint_filter_threshold_combinations": len(base_keys),
            "publication_readiness_claimed": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=[*STAGES, "verify"])
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    result = globals()[args.command](root, root / OUTPUT)
    print(json.dumps(result.get("metadata", result), indent=2))


if __name__ == "__main__":
    main()
