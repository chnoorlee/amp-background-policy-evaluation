"""Reproducible, nested evaluation of archived AMP negative-selection policies."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from feature_extraction import extract_feature_matrix


ROOT = Path(__file__).resolve().parents[1]
POLICIES = (
    "original_unmatched", "length_only_matched", "covariate_only_matched", "fully_matched"
)
MODELS = (
    "covariates_LR", "descriptors35_LR", "descriptors460_RF", "descriptors460_LGBM", "ESM_LR"
)
SCHEMES = ("random", "sequence70", "sequence40")
CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")
EDGE_COLUMNS = ["query", "target", "fident", "alnlen", "qcov", "tcov"]
PROTOCOL = {
    "version": 1,
    "selection_metric": "average_precision",
    "threshold": 0.5,
    "coverage": 0.8,
    "model_parameters": {
        "LR": {"C": [0.01, 0.1, 1.0], "max_iter": 5000},
        "RF": {"n_estimators": 200, "max_depth": 15, "min_samples_leaf": [1, 3, 8]},
        "LGBM": {"n_estimators": 200, "max_depth": -1, "num_leaves": [7, 15, 31], "learning_rate": 0.05},
    },
}


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def object_digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def versions() -> dict:
    packages = ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "threadpoolctl"]
    return {"python": platform.python_version(), **{name: importlib.metadata.version(name) for name in packages}}


def validate_frame(frame: pd.DataFrame, name: str, expected_rows: int | None = None) -> pd.DataFrame:
    required = {"sequence", "label"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{name}: missing columns {sorted(required - set(frame.columns))}")
    if frame["sequence"].isna().any():
        raise ValueError(f"{name}: missing sequences must not become literal NAN")
    result = frame.copy()
    valid = result["sequence"].map(
        lambda sequence: isinstance(sequence, str)
        and 10 <= len(sequence) <= 100
        and set(sequence).issubset(CANONICAL)
    )
    if not valid.all():
        raise ValueError(f"{name}: {int((~valid).sum())} noncanonical or out-of-range sequences")
    if result["sequence"].duplicated().any():
        raise ValueError(f"{name}: duplicate sequences, including possible conflicting labels")
    if result["label"].isna().any() or not result["label"].isin([0, 1]).all():
        raise ValueError(f"{name}: labels must be binary and nonmissing")
    result["label"] = result["label"].astype(int)
    if result["label"].nunique() != 2:
        raise ValueError(f"{name}: both classes are required")
    if expected_rows is not None and len(result) != expected_rows:
        raise ValueError(f"{name}: expected {expected_rows} rows, found {len(result)}")
    return result


def validate_policies(frames: dict[str, pd.DataFrame]) -> None:
    positive_sets = [set(frame.loc[frame.label == 1, "sequence"]) for frame in frames.values()]
    if any(positive != positive_sets[0] for positive in positive_sets[1:]):
        raise ValueError("Policies must contain exactly the same positive sequences")
    combined = pd.concat([frame[["sequence", "label"]] for frame in frames.values()])
    if combined.groupby("sequence")["label"].nunique().gt(1).any():
        raise ValueError("A sequence has conflicting labels across policies")


def prepare(root: Path, output: Path) -> dict:
    destination = output / "prepared"
    destination.mkdir(parents=True, exist_ok=True)
    source_paths = {policy: root / "results" / "reproducibility" / f"{policy}_benchmark.csv" for policy in POLICIES}
    frames = {policy: validate_frame(pd.read_csv(path), policy, 3538) for policy, path in source_paths.items()}
    validate_policies(frames)
    for policy, frame in frames.items():
        if frame.label.value_counts().to_dict() != {1: 1769, 0: 1769}:
            raise ValueError(f"{policy}: expected 1769 examples of each class")
    sequences = sorted(set().union(*(set(frame.sequence) for frame in frames.values())))
    universe = pd.DataFrame({"sequence_id": [f"s{index:05d}" for index in range(len(sequences))], "sequence": sequences})
    sequence_indices = {sequence: index for index, sequence in enumerate(sequences)}
    write_csv(destination / "universe.csv", universe)
    (destination / "universe.fasta").write_text(
        "".join(f">{row.sequence_id}\n{row.sequence}\n" for row in universe.itertuples()), encoding="ascii"
    )
    for policy, frame in frames.items():
        frame["universe_index"] = frame.sequence.map(sequence_indices)
        frame["sequence_id"] = frame.universe_index.map(lambda index: f"s{index:05d}")
        write_csv(destination / f"{policy}.csv", frame)
    print(f"Extracting sequence descriptors for {len(sequences)} unique sequences", flush=True)
    all_features = extract_feature_matrix(sequences, "all").astype(np.float32)
    descriptors35 = np.concatenate([all_features[:, :20], all_features[:, 420:435]], axis=1)
    covariates = all_features[:, [429, 424, 420]]
    cache_path = root / "results" / "strong_baselines" / "embedding_cache" / "facebook__esm2_t33_650M_UR50D_embeddings.npz"
    # The inherited local cache contains an object-array sequence index.
    with np.load(cache_path, allow_pickle=True) as cache:
        cache_sequences = cache["sequences"].tolist()
        if len(set(cache_sequences)) != len(cache_sequences):
            raise ValueError("Inherited embedding cache has duplicate sequences")
        cache_indices = {sequence: index for index, sequence in enumerate(cache_sequences)}
        missing = set(sequences) - set(cache_indices)
        if missing:
            raise ValueError(f"Inherited ESM cache lacks {len(missing)} benchmark sequences")
        embeddings = cache["embeddings"][[cache_indices[sequence] for sequence in sequences]].astype(np.float32)
    matrices = {"covariates": covariates, "descriptors35": descriptors35, "descriptors460": all_features, "ESM": embeddings}
    expected_dimensions = {"covariates": 3, "descriptors35": 35, "descriptors460": 460, "ESM": 1280}
    for name, matrix in matrices.items():
        if matrix.shape != (len(sequences), expected_dimensions[name]):
            raise ValueError(f"Unexpected feature shape in {name}: {matrix.shape}")
        if not np.isfinite(matrix).all():
            raise ValueError(f"Nonfinite features in {name}")
    np.savez_compressed(destination / "features.npz", **matrices)
    inputs = {str(path.relative_to(root)): digest(path) for path in source_paths.values()}
    inputs[str(cache_path.relative_to(root))] = digest(cache_path)
    manifest = {
        "protocol": PROTOCOL, "n_universe": len(sequences),
        "n_rows_per_policy": {policy: len(frame) for policy, frame in frames.items()},
        "input_sha256": inputs, "feature_dimensions": {name: matrix.shape[1] for name, matrix in matrices.items()},
        "feature_extractor_sha256": digest(Path(__file__).with_name("feature_extraction.py")),
        "runtime": versions(),
        "embedding_provenance": "Inherited frozen ESM-2 650M mean-pooled cache; original model revision is not recorded.",
        "prepared_sha256": {path.name: digest(path) for path in sorted(destination.iterdir()) if path.suffix in {".csv", ".fasta", ".npz"}},
    }
    write_json(destination / "manifest.json", manifest)
    print(json.dumps({"prepared": str(destination), "n_universe": len(sequences), "dimensions": manifest["feature_dimensions"]}), flush=True)
    return manifest


def load_edges(path: Path, known_ids: set[str]) -> pd.DataFrame:
    edges = pd.read_csv(path, sep="\t", names=EDGE_COLUMNS, dtype={"query": str, "target": str})
    if edges.empty:
        raise ValueError("Alignment file is empty; do not silently treat all sequences as unrelated")
    if edges.isna().any().any():
        raise ValueError("Malformed alignment rows")
    if not set(edges["query"]).union(edges["target"]).issubset(known_ids):
        raise ValueError("Alignment identifiers do not match prepared universe")
    for column in ["fident", "qcov", "tcov"]:
        edges[column] = pd.to_numeric(edges[column], errors="raise")
        if not edges[column].between(0, 1).all():
            raise ValueError(f"Alignment {column} must be a fraction in [0, 1]")
    return edges


def sequence_groups(sequence_ids: list[str], edges: pd.DataFrame, identity: float) -> tuple[np.ndarray, np.ndarray]:
    index = {sequence_id: position for position, sequence_id in enumerate(sequence_ids)}
    if len(index) != len(sequence_ids):
        raise ValueError("Sequence identifiers must be unique")
    selected = edges.loc[
        edges.fident.ge(identity) & edges.qcov.ge(PROTOCOL["coverage"]) & edges.tcov.ge(PROTOCOL["coverage"])
        & edges["query"].isin(index) & edges["target"].isin(index)
    ]
    left = selected["query"].map(index).to_numpy(dtype=int)
    right = selected["target"].map(index).to_numpy(dtype=int)
    graph = coo_matrix((np.ones(len(left), dtype=np.int8), (left, right)), shape=(len(index), len(index))).tocsr()
    _, groups = connected_components(graph, directed=False)
    return groups, np.column_stack([left, right])


def checked_splits(y: np.ndarray, groups: np.ndarray, folds: int, seed: int, grouped: bool) -> list[tuple[np.ndarray, np.ndarray]]:
    if folds < 2:
        raise ValueError("At least two folds are required")
    if grouped and len(np.unique(groups)) < folds:
        raise ValueError(f"Only {len(np.unique(groups))} groups for {folds} folds")
    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed) if grouped else StratifiedKFold(folds, shuffle=True, random_state=seed)
    splits = list(splitter.split(np.zeros(len(y)), y, groups if grouped else None))
    visits = np.zeros(len(y), dtype=int)
    for train, test in splits:
        if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
            raise ValueError("A cross-validation train or validation fold has only one class")
        if grouped and set(groups[train]).intersection(groups[test]):
            raise AssertionError("A sequence component crosses the fold boundary")
        visits[test] += 1
    if not np.all(visits == 1):
        raise AssertionError("Cross-validation does not partition all rows exactly once")
    return splits


def validate_edge_boundaries(splits: list, edges: np.ndarray, n_rows: int) -> None:
    assignment = np.full(n_rows, -1, dtype=int)
    for fold, (_, test) in enumerate(splits):
        assignment[test] = fold
    if len(edges) and np.any(assignment[edges[:, 0]] != assignment[edges[:, 1]]):
        raise AssertionError("A qualifying sequence alignment crosses test folds")


def make_model(name: str, seed: int, threads: int) -> tuple[object, dict, str]:
    feature_name, family = name.rsplit("_", 1)
    if family == "LR":
        estimator = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=5000, random_state=seed))])
        return estimator, {"model__C": [0.01, 0.1, 1.0]}, feature_name
    if family == "RF":
        estimator = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=seed, n_jobs=threads)
        return estimator, {"min_samples_leaf": [1, 3, 8]}, feature_name
    if family == "LGBM":
        from lightgbm import LGBMClassifier

        estimator = LGBMClassifier(
            n_estimators=200, max_depth=-1, learning_rate=0.05, random_state=seed,
            n_jobs=threads, verbosity=-1, deterministic=True, force_col_wise=True,
        )
        return estimator, {"num_leaves": [7, 15, 31]}, feature_name
    raise ValueError(f"Unknown model {name}")


def metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Probabilities must be finite and in [0, 1]")
    predicted = probability >= PROTOCOL["threshold"]
    return {
        "AUROC": float(roc_auc_score(y, probability)),
        "AP": float(average_precision_score(y, probability)),
        "F1": float(f1_score(y, predicted, zero_division=0)),
        "MCC": float(matthews_corrcoef(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "Brier": float(brier_score_loss(y, probability)),
    }


def prepared_inputs(output: Path) -> tuple[dict, dict, pd.DataFrame]:
    destination = output / "prepared"
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["prepared_sha256"].items():
        if digest(destination / name) != expected:
            raise ValueError(f"Prepared file changed: {name}; prepare again before evaluation")
    current_extractor = digest(Path(__file__).with_name("feature_extraction.py"))
    if current_extractor != manifest["feature_extractor_sha256"]:
        raise ValueError("Feature-extraction source changed since preparation")
    with np.load(destination / "features.npz", allow_pickle=False) as archive:
        features = {name: archive[name] for name in archive.files}
    universe = pd.read_csv(destination / "universe.csv")
    return manifest, features, universe


def validate_alignment_manifest(edge_path: Path, universe_path: Path) -> str:
    path = edge_path.with_name("manifest.json")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    expected = digest(universe_path)
    if metadata.get("status") != "complete":
        raise ValueError("Alignment search did not complete")
    if metadata.get("query_sha256") != expected or metadata.get("target_sha256") != expected:
        raise ValueError("Alignment inputs do not match the prepared sequence universe")
    if metadata.get("edges_sha256") != digest(edge_path):
        raise ValueError("Alignment edges changed after the recorded search")
    return digest(path)


def run(args: argparse.Namespace) -> str:
    output = args.output
    manifest, features, universe = prepared_inputs(output)
    edge_path = args.edges or output / "alignments" / "edges.tsv"
    grouped_requested = any(scheme != "random" for scheme in args.schemes)
    alignment_hash = (validate_alignment_manifest(edge_path, output / "prepared" / "universe.fasta")
                      if edge_path.exists() else None)
    edges = load_edges(edge_path, set(universe.sequence_id)) if grouped_requested else None
    # Hash edges even for random-only runs when present, so later grouped runs resume the same experiment.
    context = {
        "prepared_manifest_sha256": digest(output / "prepared" / "manifest.json"),
        "edges_sha256": digest(edge_path) if edge_path.exists() else None,
        "alignment_manifest_sha256": alignment_hash,
        "runner_sha256": digest(Path(__file__)), "protocol": PROTOCOL,
        "outer_folds": args.outer_folds, "inner_folds": args.inner_folds,
        "threads": args.threads, "runtime": versions(), "smoke": args.smoke,
    }
    fingerprint = object_digest(context)
    run_dir = output / "runs" / fingerprint[:16]
    write_json(run_dir / "manifest.json", {"fingerprint": fingerprint, **context})
    print(json.dumps({"run_directory": str(run_dir), "smoke": args.smoke}), flush=True)
    preflight = []
    for policy in args.policies:
        frame = validate_frame(pd.read_csv(output / "prepared" / f"{policy}.csv"), policy)
        y = frame.label.to_numpy()
        indices = frame.universe_index.to_numpy(dtype=int)
        for scheme in args.schemes:
            grouped = scheme != "random"
            groups, local_edges = sequence_groups(frame.sequence_id.tolist(), edges, 0.7 if scheme == "sequence70" else 0.4) if grouped else (np.arange(len(frame)), np.empty((0, 2), dtype=int))
            counts = np.bincount(groups)
            for seed in args.seeds:
                outer = checked_splits(y, groups, args.outer_folds, seed, grouped)
                if grouped:
                    validate_edge_boundaries(outer, local_edges, len(y))
                inner_splits = {
                    fold: checked_splits(y[train], groups[train], args.inner_folds, seed + 1000 + fold, grouped)
                    for fold, (train, _) in enumerate(outer)
                }
                preflight.append({
                    "policy": policy, "scheme": scheme, "seed": seed, "n_groups": len(counts),
                    "largest_group_fraction": float(counts.max() / len(frame)),
                    "class_counts": {str(label): int((y == label).sum()) for label in [0, 1]},
                    "test_class_counts": [{str(label): int((y[test] == label).sum()) for label in [0, 1]} for _, test in outer],
                    "qualifying_alignment_rows": len(local_edges),
                })
                split_frame = frame[["sequence_id", "label"]].copy()
                split_frame["group"] = groups
                split_frame["fold"] = -1
                for fold, (_, test) in enumerate(outer):
                    split_frame.loc[test, "fold"] = fold
                write_csv(run_dir / "splits" / f"{policy}__{scheme}__{seed}.csv", split_frame)
                write_json(run_dir / "preflight.json", preflight)
                if args.command == "preflight":
                    continue
                for model_name in args.models:
                    for fold, (train, test) in enumerate(outer):
                        job_dir = run_dir / "jobs" / policy / scheme / str(seed) / model_name / str(fold)
                        result_path = job_dir / "result.json"
                        prediction_path = job_dir / "predictions.csv"
                        if result_path.exists():
                            previous = json.loads(result_path.read_text(encoding="utf-8"))
                            if previous["fingerprint"] != fingerprint or not prediction_path.exists() or digest(prediction_path) != previous["predictions_sha256"]:
                                raise ValueError(f"Invalid cached evaluation job: {job_dir}")
                            print(f"Resume {policy} {scheme} seed={seed} {model_name} fold={fold}", flush=True)
                            continue
                        estimator, grid, feature_name = make_model(model_name, seed, args.threads)
                        x = features[feature_name][indices]
                        search = GridSearchCV(estimator, grid, scoring="average_precision", cv=inner_splits[fold], refit=True, n_jobs=1, error_score="raise", return_train_score=False)
                        started = time.perf_counter()
                        with warnings.catch_warnings(), threadpool_limits(limits=args.threads):
                            warnings.simplefilter("error", ConvergenceWarning)
                            search.fit(x[train], y[train])
                        fit_seconds = time.perf_counter() - started
                        started = time.perf_counter()
                        probability = search.predict_proba(x[test])[:, 1]
                        predict_seconds = time.perf_counter() - started
                        predicted = frame.iloc[test][["sequence_id", "sequence", "label"]].copy()
                        predicted["probability"] = probability
                        predicted["fold"] = fold
                        predicted["seed"] = seed
                        predicted["group"] = groups[test]
                        write_csv(prediction_path, predicted)
                        record = {
                            "fingerprint": fingerprint, "policy": policy, "scheme": scheme, "seed": seed,
                            "model": model_name, "fold": fold, "n_train": len(train), "n_test": len(test),
                            "selected_params": search.best_params_, "inner_AP": float(search.best_score_),
                            "candidate_params": search.cv_results_["params"],
                            "candidate_mean_AP": search.cv_results_["mean_test_score"].tolist(),
                            "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
                            "metrics": metrics(y[test], probability), "predictions_sha256": digest(prediction_path),
                        }
                        write_json(result_path, record)
                        print(f"Done {policy} {scheme} seed={seed} {model_name} fold={fold} AP={record['metrics']['AP']:.4f} seconds={fit_seconds:.1f}", flush=True)
    if args.command == "run":
        summarize(output, fingerprint[:16])
    else:
        print(f"Preflight passed for {len(preflight)} policy/scheme/seed combinations", flush=True)
    return fingerprint[:16]


def summarize(output: Path, run_id: str) -> pd.DataFrame:
    run_dir = output / "runs" / run_id
    context = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    records = []
    predictions = []
    for result_path in sorted((run_dir / "jobs").glob("*/*/*/*/*/result.json")):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result["fingerprint"] != context["fingerprint"]:
            raise ValueError(f"Mismatched result fingerprint: {result_path}")
        prediction_path = result_path.with_name("predictions.csv")
        if digest(prediction_path) != result["predictions_sha256"]:
            raise ValueError(f"Changed prediction file: {prediction_path}")
        predicted = pd.read_csv(prediction_path)
        for name in ["policy", "scheme", "model"]:
            predicted[name] = result[name]
        predictions.append(predicted)
        records.append({key: result[key] for key in ["policy", "scheme", "seed", "model", "fold", "fit_seconds", "predict_seconds"]} | result["metrics"])
    if not predictions:
        raise ValueError(f"No completed evaluation jobs in {run_dir}")
    all_predictions = pd.concat(predictions, ignore_index=True)
    write_csv(run_dir / "fold_metrics.csv", pd.DataFrame(records))
    write_csv(run_dir / "oof_predictions.csv", all_predictions)
    aggregated = []
    for key, frame in all_predictions.groupby(["policy", "scheme", "model", "seed"], sort=True):
        if frame.sequence_id.duplicated().any():
            raise ValueError(f"Repeated sequence in out-of-fold predictions: {key}")
        complete = frame.fold.nunique() == context["outer_folds"]
        expected_rows = len(pd.read_csv(output / "prepared" / f"{key[0]}.csv"))
        complete = bool(complete and len(frame) == expected_rows)
        row = dict(zip(["policy", "scheme", "model", "seed"], key))
        row.update({"complete": complete, "smoke": context["smoke"], "n": len(frame)})
        row.update(metrics(frame.label.to_numpy(), frame.probability.to_numpy()))
        aggregated.append(row)
    summary = pd.DataFrame(aggregated)
    write_csv(run_dir / "seed_metrics.csv", summary)
    metric_names = ["AUROC", "AP", "F1", "MCC", "precision", "recall", "Brier"]
    complete_summary = summary.loc[summary.complete]
    if not complete_summary.empty:
        grouped = complete_summary.groupby(["policy", "scheme", "model"], sort=True)
        means = grouped[metric_names].mean().add_suffix("_mean")
        deviations = grouped[metric_names].std(ddof=1).add_suffix("_seed_sd")
        joined = means.join(deviations).join(grouped.size().rename("n_seeds")).reset_index()
        joined["smoke"] = context["smoke"]
        write_csv(run_dir / "aggregate_metrics.csv", joined)
    print(f"Summary: {run_dir / 'seed_metrics.csv'}", flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "preflight", "run", "summarize"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "bib_revision")
    parser.add_argument("--edges", type=Path)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--schemes", nargs="+", choices=SCHEMES, default=list(SCHEMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not args.smoke and (args.outer_folds != 5 or args.inner_folds != 3 or not set(args.seeds).issubset({42, 43, 44})):
        parser.error("Nonstandard fold counts or seeds require --smoke")
    if args.command == "summarize" and not args.run_id:
        parser.error("summarize requires --run-id")
    return args


def main() -> None:
    args = parse_args()
    if args.command == "prepare":
        prepare(args.root.resolve(), args.output.resolve())
    elif args.command in {"run", "preflight"}:
        run(args)
    else:
        summarize(args.output, args.run_id)


if __name__ == "__main__":
    main()
