"""Censoring-aware external AMP evaluation with auditable frozen-model features."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_limits

from bib_benchmark import (
    CANONICAL, EDGE_COLUMNS, MODELS, POLICIES, ROOT, checked_splits, digest,
    load_edges, make_model, metrics, object_digest, prepared_inputs,
    sequence_groups, validate_alignment_manifest, versions, write_csv, write_json,
)
from feature_extraction import extract_feature_matrix


ESM_MODEL = "facebook/esm2_t33_650M_UR50D"
ESM_REVISION = "08e4846e537177426273712802403f7ba8261b6c"
PRIMARY_STRAINS = ("Escherichia coli ATCC 11775", "Staphylococcus aureus ATCC 12600")
SCORE_NAMES = ("AUROC", "AP", "F1", "MCC", "precision", "recall", "Brier")
EXTERNAL_PROTOCOL = {
    "version": 1, "training_seed": 42, "inner_folds": 3,
    "inner_scheme": "sequence70", "activity_thresholds_uM": [16.0, 32.0, 64.0],
    "primary_strains": list(PRIMARY_STRAINS), "primary_threshold_uM": 32.0,
    "qmap_endpoint": "upstream_species_consensus_le_32_exploratory",
    "filters": ["exact_disjoint", "sequence70_disjoint"],
    "bootstrap_replicates": 2000, "bootstrap_seed": 42,
    "embedding_check": {"n": 10, "minimum_cosine": 0.9999, "maximum_relative_error": 0.01},
}


def valid_sequence(sequence: object) -> bool:
    return isinstance(sequence, str) and 10 <= len(sequence) <= 100 and set(sequence).issubset(CANONICAL)


def source_frames(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    directory = root / "data" / "bib_revision" / "qmap"
    paths = {"AmpDiffusion": directory / "ampdiffusion_assay_panel.csv", "QMAP": directory / "qmap_consensus_unique.csv"}
    frames = {name: pd.read_csv(path) for name, path in paths.items()}
    for name, frame in frames.items():
        if "sequence" not in frame or not frame.sequence.map(valid_sequence).all():
            raise ValueError(f"{name}: curated sequences must be nonmissing uppercase canonical 10-100mers")
        if frame.duplicated(["sequence", "endpoint"]).any():
            raise ValueError(f"{name}: repeated sequence-endpoint records")
    assay, qmap = frames["AmpDiffusion"], frames["QMAP"]
    if not assay.mic_unit.eq("uM").all():
        raise ValueError("AmpDiffusion MIC values must have explicitly recorded uM units")
    if not assay.mic_relation.isin(["=", ">"]).all():
        raise ValueError("AmpDiffusion has unsupported censoring relations")
    if not pd.to_numeric(assay.mic_value, errors="raise").gt(0).all():
        raise ValueError("MIC must be positive")
    if not qmap.label.isin([0, 1]).all() or not qmap.threshold.eq(32).all():
        raise ValueError("QMAP must contain binary labels at the frozen threshold 32")
    concentrations = qmap[["mic_min", "mic_mean", "mic_max"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(concentrations.to_numpy()).all() or not concentrations.gt(0).all().all():
        raise ValueError("QMAP consensus concentrations must be positive and finite")
    if not (qmap.mic_min.le(qmap.mic_mean) & qmap.mic_mean.le(qmap.mic_max)).all():
        raise ValueError("QMAP consensus mean must lie within its recorded bounds")
    if not qmap.label.eq(qmap.mic_mean.le(32).astype(int)).all():
        raise ValueError("QMAP labels disagree with recorded upstream consensus means")
    return assay, qmap, {str(path.relative_to(root)): digest(path) for path in paths.values()}


def mean_pool_residues(hidden, attention_mask):
    import torch

    pooled = []
    for row in range(hidden.shape[0]):
        positions = torch.nonzero(attention_mask[row].bool(), as_tuple=False).flatten()
        if positions.numel() < 3:
            raise ValueError("ESM sequence has no residue positions between BOS and EOS")
        pooled.append(hidden[row, positions[1:-1]].mean(dim=0))
    return torch.stack(pooled)


def compare_embeddings(reference: np.ndarray, computed: np.ndarray) -> dict:
    if reference.shape != computed.shape or reference.ndim != 2:
        raise ValueError("Embedding verification shapes differ")
    if not np.isfinite(reference).all() or not np.isfinite(computed).all():
        raise ValueError("Embedding verification encountered nonfinite values")
    norm = np.linalg.norm(reference, axis=1)
    computed_norm = np.linalg.norm(computed, axis=1)
    if np.any(norm == 0) or np.any(computed_norm == 0):
        raise ValueError("Embedding verification encountered zero vectors")
    cosine = np.sum(reference * computed, axis=1) / (norm * computed_norm)
    relative_error = np.linalg.norm(reference - computed, axis=1) / norm
    limits = EXTERNAL_PROTOCOL["embedding_check"]
    return {
        "cosine_per_sequence": cosine.astype(float).tolist(),
        "relative_error_per_sequence": relative_error.astype(float).tolist(),
        "minimum_cosine": float(cosine.min()), "maximum_relative_error": float(relative_error.max()),
        "passed": bool(cosine.min() >= limits["minimum_cosine"] and relative_error.max() <= limits["maximum_relative_error"]),
    }


def esm_embeddings(sequences: list[str], root: Path, destination: Path, batch_size: int) -> tuple[np.ndarray, dict]:
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModel, AutoTokenizer

    cache_path = root / "results" / "strong_baselines" / "embedding_cache" / "facebook__esm2_t33_650M_UR50D_embeddings.npz"
    with np.load(cache_path, allow_pickle=True) as archive:
        cached_sequences = archive["sequences"].tolist()
        cached_vectors = archive["embeddings"].astype(np.float32)
    if len(set(cached_sequences)) != len(cached_sequences):
        raise ValueError("Duplicate inherited ESM cache keys")
    cached_index = {sequence: index for index, sequence in enumerate(cached_sequences)}
    missing = sorted(set(sequences) - set(cached_sequences))
    write_json(destination / "embedding_plan.json", {
        "n_external": len(sequences), "n_inherited": len(sequences) - len(missing), "n_missing": len(missing),
        "inherited_cache_sha256": digest(cache_path), "model": ESM_MODEL,
    })
    print(f"ESM external={len(sequences)} inherited={len(sequences) - len(missing)} missing={len(missing)}", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("External ESM generation requires the planned CUDA device; no silent CPU fallback")
    info = HfApi().model_info(ESM_MODEL, revision=ESM_REVISION)
    revision = info.sha
    if revision != ESM_REVISION:
        raise ValueError("Model registry did not resolve the specified immutable revision")
    files = {sibling.rfilename for sibling in info.siblings}
    if "model.safetensors" in files:
        weight_patterns = ["model.safetensors"]
    elif "model.safetensors.index.json" in files:
        weight_patterns = ["model.safetensors.index.json", "model-*.safetensors"]
    else:
        weight_patterns = ["pytorch_model.bin"]
    snapshot = Path(snapshot_download(
        ESM_MODEL, revision=revision,
        allow_patterns=["config.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", *weight_patterns],
    ))
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    model = AutoModel.from_pretrained(str(snapshot), local_files_only=True).float().eval().to("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def infer(batch_sequences: list[str]) -> np.ndarray:
        encoded = tokenizer(batch_sequences, add_special_tokens=True, padding=True, truncation=False, return_tensors="pt")
        if not np.array_equal(encoded["attention_mask"].sum(dim=1).numpy(), np.array([len(sequence) + 2 for sequence in batch_sequences])):
            raise ValueError("Tokenization does not represent every amino-acid residue exactly once")
        encoded = {key: value.to("cuda") for key, value in encoded.items()}
        with torch.inference_mode():
            states = model(**encoded).last_hidden_state
            return mean_pool_residues(states, encoded["attention_mask"]).cpu().numpy().astype(np.float32)

    eligible = sorted(sequence for sequence in cached_sequences if valid_sequence(sequence))
    verification_indices = np.linspace(0, len(eligible) - 1, EXTERNAL_PROTOCOL["embedding_check"]["n"], dtype=int)
    verification_sequences = [eligible[index] for index in verification_indices]
    verified_vectors = np.vstack([infer(verification_sequences[start:start + batch_size]) for start in range(0, len(verification_sequences), batch_size)])
    check = compare_embeddings(cached_vectors[[cached_index[sequence] for sequence in verification_sequences]], verified_vectors)
    check.update({"sequences": verification_sequences, "resolved_revision": revision})
    write_json(destination / "embedding_cache_verification.json", check)
    if not check["passed"]:
        raise RuntimeError("New ESM embeddings do not match inherited cache; stop before mixing representations")
    matrix = np.empty((len(sequences), 1280), dtype=np.float32)
    output_index = {sequence: index for index, sequence in enumerate(sequences)}
    for sequence in set(sequences).intersection(cached_index):
        matrix[output_index[sequence]] = cached_vectors[cached_index[sequence]]
    weight_hashes = {path.name: digest(path) for path in sorted(snapshot.iterdir()) if path.name.endswith((".safetensors", ".bin"))}
    embedding_context = {
        "revision": revision, "weights_sha256": weight_hashes, "inherited_cache_sha256": digest(cache_path),
        "pooling": "last_hidden_state_mean_excluding_BOS_EOS_padding", "dtype": "float32", "tf32": False,
        "torch": torch.__version__, "transformers": importlib.metadata.version("transformers"),
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "batch_size": batch_size, "source_sha256": digest(Path(__file__)),
    }
    chunk_directory = destination / "embedding_chunks" / object_digest(embedding_context)[:16]
    chunk_directory.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for start in range(0, len(missing), batch_size):
        batch = missing[start:start + batch_size]
        path = chunk_directory / f"{start:06d}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                if archive["sequences"].tolist() != batch:
                    raise ValueError(f"Embedding chunk has different sequences: {path}")
                vectors = archive["embeddings"]
        else:
            vectors = infer(batch)
            np.savez_compressed(path, sequences=np.array(batch), embeddings=vectors)
        if vectors.shape != (len(batch), 1280) or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid embedding chunk: {path}")
        for sequence, vector in zip(batch, vectors):
            matrix[output_index[sequence]] = vector
        if start % (batch_size * 25) == 0:
            print(f"ESM generated or resumed {min(start + batch_size, len(missing))}/{len(missing)}", flush=True)
    embedding_context.update({"elapsed_seconds": time.perf_counter() - started, "n_inherited": len(sequences) - len(missing), "n_generated": len(missing), "verification": check})
    return matrix, embedding_context


def prepare(root: Path, output: Path, batch_size: int, descriptors_only: bool) -> dict:
    assay, qmap, source_hashes = source_frames(root)
    destination = output / "external"
    destination.mkdir(parents=True, exist_ok=True)
    sequences = sorted(set(assay.sequence).union(qmap.sequence))
    universe = pd.DataFrame({"sequence_id": [f"e{index:05d}" for index in range(len(sequences))], "sequence": sequences})
    write_csv(destination / "universe.csv", universe)
    (destination / "universe.fasta").write_text("".join(f">{row.sequence_id}\n{row.sequence}\n" for row in universe.itertuples()), encoding="ascii")
    print(f"External universe ready: {len(sequences)} sequences at {destination / 'universe.fasta'}", flush=True)
    descriptors = extract_feature_matrix(sequences, "all").astype(np.float32)
    features = {
        "covariates": descriptors[:, [429, 424, 420]],
        "descriptors35": np.concatenate([descriptors[:, :20], descriptors[:, 420:435]], axis=1),
        "descriptors460": descriptors,
    }
    embedding_metadata = None
    if not descriptors_only:
        features["ESM"], embedding_metadata = esm_embeddings(sequences, root, destination, batch_size)
    if any(not np.isfinite(matrix).all() for matrix in features.values()):
        raise ValueError("External features contain nonfinite values")
    np.savez_compressed(destination / "features.npz", **features)
    manifest = {
        "source_sha256": source_hashes, "n_unique": len(sequences),
        "assay_n_unique": assay.sequence.nunique(), "qmap_n_unique": qmap.sequence.nunique(),
        "feature_extractor_sha256": digest(Path(__file__).with_name("feature_extraction.py")),
        "feature_dimensions": {name: matrix.shape[1] for name, matrix in features.items()},
        "descriptors_only": descriptors_only, "ESM": embedding_metadata,
        "prepared_sha256": {name: digest(destination / name) for name in ["universe.csv", "universe.fasta", "features.npz"]},
        "protocol": EXTERNAL_PROTOCOL,
    }
    write_json(destination / "manifest.json", manifest)
    return manifest


def censoring_labels(values: np.ndarray, relations: np.ndarray, threshold: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    relations = np.asarray(relations)
    if not np.isfinite(values).all() or np.any(values <= 0) or not np.isin(relations, ["=", ">"]).all():
        raise ValueError("Invalid measured MIC or censoring relation")
    labels = np.full(len(values), np.nan)
    exact = relations == "="
    labels[exact] = (values[exact] <= threshold).astype(int)
    labels[(relations == ">") & (values >= threshold)] = 0
    return labels


def common_cohorts(external: pd.DataFrame, training: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    if not set(edges["query"]).issubset(set(external.sequence_id)) or not set(edges["target"]).issubset(set(training.sequence_id)):
        raise ValueError("External alignments must run from external e IDs to training-union s IDs")
    result = external.copy()
    result["exact_overlap"] = result.sequence.isin(set(training.sequence))
    neighbors = set(edges.loc[edges.fident.ge(0.7) & edges.qcov.ge(0.8) & edges.tcov.ge(0.8), "query"])
    result["sequence70_neighbor"] = result.sequence_id.isin(neighbors)
    result["exact_disjoint"] = ~result.exact_overlap
    result["sequence70_disjoint"] = ~result.exact_overlap & ~result.sequence70_neighbor
    return result


def validate_external_alignment_manifest(edge_path: Path, query_path: Path, target_path: Path) -> str:
    path = edge_path.with_name("manifest.json")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata.get("status") != "complete":
        raise ValueError("External alignment search did not complete")
    if metadata.get("query_sha256") != digest(query_path):
        raise ValueError("External alignment query does not match the external sequence universe")
    if metadata.get("target_sha256") != digest(target_path):
        raise ValueError("External alignment target does not match the training sequence universe")
    if metadata.get("edges_sha256") != digest(edge_path):
        raise ValueError("External alignment edges changed after the recorded search")
    return digest(path)


def validate_evaluation_alignments(output: Path) -> dict[str, str]:
    training_fasta = output / "prepared" / "universe.fasta"
    return {
        "internal_alignment_manifest_sha256": validate_alignment_manifest(
            output / "alignments" / "edges.tsv", training_fasta,
        ),
        "external_alignment_manifest_sha256": validate_external_alignment_manifest(
            output / "external" / "alignments" / "edges.tsv",
            output / "external" / "universe.fasta", training_fasta,
        ),
    }


def validate_feature_provenance(external: dict, training: dict, extractor_path: Path, require_esm: bool) -> None:
    expected = digest(extractor_path)
    if external.get("feature_extractor_sha256") != expected or training.get("feature_extractor_sha256") != expected:
        raise ValueError("External and training features must use the current identical feature extractor")
    embedding_metadata = external.get("ESM")
    if require_esm and not embedding_metadata:
        raise ValueError("External ESM provenance is missing")
    if embedding_metadata:
        cache_filename = "facebook__esm2_t33_650M_UR50D_embeddings.npz"
        cache_hashes = [value for path, value in training.get("input_sha256", {}).items()
                        if path.replace("\\", "/").split("/")[-1] == cache_filename]
        if len(cache_hashes) != 1 or embedding_metadata.get("inherited_cache_sha256") != cache_hashes[0]:
            raise ValueError("External ESM inherited cache differs from the training feature cache")


def endpoint_scores(frame: pd.DataFrame) -> dict:
    y = frame.label.to_numpy(dtype=int)
    probability = frame.probability.to_numpy(dtype=float)
    result = {"n": len(frame), "n_positive": int(y.sum()), "n_negative": int(len(y) - y.sum())}
    both_classes = len(np.unique(y)) == 2
    result.update(metrics(y, probability) if both_classes else {name: None for name in SCORE_NAMES})
    result["undefined_reason"] = None if both_classes else "fewer_than_two_observed_classes"
    if len(frame) and not both_classes:
        result["Brier"] = float(brier_score_loss(y, probability))
    order = np.lexsort((frame.sequence.to_numpy(dtype=str), -probability))
    for rank in [10, 20]:
        result[f"P_at_{rank}"] = float(y[order[:rank]].mean()) if len(frame) >= rank else None
    if "mic_relation" in frame:
        uncensored = frame.loc[frame.mic_relation.eq("=")]
        result["n_uncensored"] = len(uncensored)
        if len(uncensored) >= 3 and uncensored.mic_value.nunique() > 1 and uncensored.probability.nunique() > 1:
            result["uncensored_Spearman"] = float(spearmanr(uncensored.probability, -np.log2(uncensored.mic_value)).statistic)
        else:
            result["uncensored_Spearman"] = None
        result["Spearman_scope"] = "only_uncensored_MIC_records; score_vs_negative_log2_MIC"
    return result


def bootstrap_policy_contrast(frame: pd.DataFrame, replicates: int = 2000, seed: int = 42) -> list[dict]:
    if frame.sequence.duplicated().any():
        raise ValueError("Bootstrap unit must be one peptide per endpoint")
    frame = frame.sort_values("sequence").reset_index(drop=True)
    y = frame.label.to_numpy(dtype=int)
    if len(np.unique(y)) < 2:
        return [{"metric": metric, "point_difference": None, "lower_95": None, "upper_95": None, "valid_replicates": 0, "undefined_reason": "fewer_than_two_classes"} for metric in ["AP", "AUROC"]]
    original = frame.original_unmatched.to_numpy(dtype=float)
    matched = frame.fully_matched.to_numpy(dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(frame), size=(replicates, len(frame)))
    output = []
    for name, scorer in [("AP", average_precision_score), ("AUROC", roc_auc_score)]:
        differences = [float(scorer(y[index], matched[index]) - scorer(y[index], original[index])) for index in draws if len(np.unique(y[index])) == 2]
        interval = np.quantile(differences, [0.025, 0.975]) if differences else [None, None]
        output.append({
            "metric": name, "point_difference": float(scorer(y, matched) - scorer(y, original)),
            "lower_95": float(interval[0]) if interval[0] is not None else None,
            "upper_95": float(interval[1]) if interval[1] is not None else None,
            "valid_replicates": len(differences), "requested_replicates": replicates, "seed": seed,
            "direction": "fully_matched_minus_original_unmatched",
            "uncertainty_scope": "paired_peptide_resampling_conditional_on_fitted_models",
        })
    return output


def endpoint_frames(assay: pd.DataFrame, qmap: pd.DataFrame):
    for strain, frame in assay.groupby("strain", sort=True):
        for threshold in EXTERNAL_PROTOCOL["activity_thresholds_uM"]:
            selected = frame.copy()
            selected["label"] = censoring_labels(selected.mic_value.to_numpy(), selected.mic_relation.to_numpy(), threshold)
            uncertain = int(selected.label.isna().sum())
            selected = selected.loc[selected.label.notna()].copy()
            selected["label"] = selected.label.astype(int)
            yield {"dataset": "AmpDiffusion", "endpoint": strain, "threshold": threshold, "uncertain_excluded": uncertain, "primary": strain in PRIMARY_STRAINS and threshold == 32}, selected
    for species, frame in qmap.groupby("species", sort=True):
        yield {"dataset": "QMAP", "endpoint": species, "threshold": 32.0, "uncertain_excluded": 0, "primary": False}, frame.copy()


def evaluate(args: argparse.Namespace) -> str:
    destination = args.output / "external"
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["prepared_sha256"].items():
        if digest(destination / name) != expected:
            raise ValueError(f"External prepared input changed: {name}")
    assay, qmap, source_hashes = source_frames(args.root)
    if source_hashes != manifest["source_sha256"]:
        raise ValueError("Curated external sources changed after feature preparation")
    training_manifest, training_features, training_universe = prepared_inputs(args.output)
    validate_feature_provenance(
        manifest, training_manifest, Path(__file__).with_name("feature_extraction.py"),
        require_esm="ESM_LR" in args.models,
    )
    external_universe = pd.read_csv(destination / "universe.csv")
    with np.load(destination / "features.npz", allow_pickle=False) as archive:
        external_features = {name: archive[name] for name in archive.files}
    if any(name.rsplit("_", 1)[0] not in external_features for name in args.models):
        raise ValueError("Requested models require features not yet generated")
    internal_edge_path = args.output / "alignments" / "edges.tsv"
    external_edge_path = destination / "alignments" / "edges.tsv"
    alignment_manifest_hashes = validate_evaluation_alignments(args.output)
    internal_edges = load_edges(internal_edge_path, set(training_universe.sequence_id))
    external_edges = load_edges(external_edge_path, set(training_universe.sequence_id).union(external_universe.sequence_id))
    cohort = common_cohorts(external_universe, training_universe, external_edges)
    context = {
        "runner_sha256": digest(Path(__file__)), "benchmark_runner_sha256": digest(Path(__file__).with_name("bib_benchmark.py")),
        "training_manifest_sha256": digest(args.output / "prepared" / "manifest.json"),
        "external_manifest_sha256": digest(destination / "manifest.json"),
        "internal_edges_sha256": digest(internal_edge_path), "external_edges_sha256": digest(external_edge_path),
        **alignment_manifest_hashes,
        "protocol": EXTERNAL_PROTOCOL, "runtime": versions(), "threads": args.threads,
        "requested_bootstrap_replicates": args.bootstrap_replicates,
    }
    fingerprint = object_digest(context)
    run_dir = destination / "runs" / fingerprint[:16]
    write_json(run_dir / "manifest.json", {"fingerprint": fingerprint, **context})
    write_csv(run_dir / "cohort_membership.csv", cohort)
    probabilities = []
    for policy in args.policies:
        train = pd.read_csv(args.output / "prepared" / f"{policy}.csv")
        labels = train.label.to_numpy(dtype=int)
        groups, _ = sequence_groups(train.sequence_id.tolist(), internal_edges, 0.7)
        inner = checked_splits(labels, groups, 3, 42, True)
        indices = train.universe_index.to_numpy(dtype=int)
        for model_name in args.models:
            job_dir = run_dir / "models" / policy / model_name
            record_path = job_dir / "result.json"
            model_path = job_dir / "model.joblib"
            probability_path = job_dir / "probabilities.csv"
            if record_path.exists():
                record = json.loads(record_path.read_text(encoding="utf-8"))
                if record["fingerprint"] != fingerprint or digest(probability_path) != record["probabilities_sha256"] or digest(model_path) != record["model_sha256"]:
                    raise ValueError(f"Invalid resumed external model job: {job_dir}")
                predicted = pd.read_csv(probability_path)
                print(f"Resume external {policy} {model_name}", flush=True)
            else:
                estimator, grid, feature_name = make_model(model_name, 42, args.threads)
                search = GridSearchCV(estimator, grid, scoring="average_precision", cv=inner, refit=True, n_jobs=1, error_score="raise")
                started = time.perf_counter()
                with warnings.catch_warnings(), threadpool_limits(limits=args.threads):
                    warnings.simplefilter("error", ConvergenceWarning)
                    search.fit(training_features[feature_name][indices], labels)
                fit_seconds = time.perf_counter() - started
                predicted = external_universe.copy()
                predicted["probability"] = search.predict_proba(external_features[feature_name])[:, 1]
                if not np.isfinite(predicted.probability).all() or not predicted.probability.between(0, 1).all():
                    raise ValueError("Invalid external probabilities")
                write_csv(probability_path, predicted)
                joblib.dump(search.best_estimator_, model_path, compress=3)
                record = {
                    "fingerprint": fingerprint, "policy": policy, "model": model_name,
                    "n_train": len(train), "selected_params": search.best_params_, "inner_AP": float(search.best_score_),
                    "candidate_params": search.cv_results_["params"], "candidate_mean_AP": search.cv_results_["mean_test_score"].tolist(),
                    "fit_seconds": fit_seconds, "model_sha256": digest(model_path), "probabilities_sha256": digest(probability_path),
                }
                write_json(record_path, record)
                print(f"Done external {policy} {model_name} seconds={fit_seconds:.1f}", flush=True)
            predicted["policy"] = policy
            predicted["model"] = model_name
            probabilities.append(predicted)
    all_probabilities = pd.concat(probabilities, ignore_index=True)
    write_csv(run_dir / "probabilities.csv", all_probabilities)
    records, contrasts = [], []
    for endpoint, source in endpoint_frames(assay, qmap):
        source = source.merge(cohort, on="sequence", validate="many_to_one")
        for filter_name in EXTERNAL_PROTOCOL["filters"]:
            selected = source.loc[source[filter_name]].copy()
            for model_name in args.models:
                model_predictions = all_probabilities.loc[all_probabilities.model.eq(model_name)]
                scored = selected.merge(model_predictions[["sequence", "probability", "policy"]], on="sequence", validate="one_to_many")
                for policy in args.policies:
                    frame = scored.loc[scored.policy.eq(policy)]
                    records.append({**endpoint, "filter": filter_name, "model": model_name, "policy": policy, "before_training_overlap_filter": len(source), **endpoint_scores(frame)})
                if endpoint["primary"] and {"fully_matched", "original_unmatched"}.issubset(args.policies):
                    paired = scored.pivot(index="sequence", columns="policy", values="probability").reset_index()
                    paired = paired.merge(selected[["sequence", "label"]], on="sequence", validate="one_to_one")
                    for contrast in bootstrap_policy_contrast(paired, args.bootstrap_replicates):
                        contrasts.append({**endpoint, "filter": filter_name, "model": model_name, **contrast})
    write_csv(run_dir / "endpoint_metrics.csv", pd.DataFrame(records))
    write_csv(run_dir / "paired_bootstrap.csv", pd.DataFrame(contrasts))
    write_json(run_dir / "completion.json", {
        "models_completed": len(probabilities), "expected_models": len(POLICIES) * len(MODELS),
        "bootstrap_replicates": args.bootstrap_replicates,
        "protocol_deviations": [] if args.bootstrap_replicates == 2000 else ["Nonstandard bootstrap count; smoke or partial evaluation only"],
    })
    print(f"External results: {run_dir}", flush=True)
    return fingerprint[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "evaluate"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "bib_revision")
    parser.add_argument("--descriptors-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.bootstrap_replicates) < 1:
        parser.error("Batch size, threads and bootstrap replicates must be positive")
    if args.command == "prepare":
        prepare(args.root, args.output, args.batch_size, args.descriptors_only)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
