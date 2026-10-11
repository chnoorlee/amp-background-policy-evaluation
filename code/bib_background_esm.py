"""ESM probes on the sealed repeated-background cohorts and common folds."""

from __future__ import annotations

import argparse
import io
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_limits

import bib_background_robustness as bg
import bib_benchmark as primary
from bib_external_evaluation import ESM_MODEL, ESM_REVISION, esm_embeddings


ROOT = primary.ROOT
DEFAULT_OUTPUT = ROOT / "results/bib_revision/background_esm_20260914"
PROTOCOL = {
    "model": "ESM_LR", "ESM_model": ESM_MODEL, "revision": ESM_REVISION,
    "batch_size": 4, "threads": 4, "training_seed": 42,
    "C": [0.01, 0.1, 1.0], "inner_folds": 3,
    "selection": "mean_inner_fold_AP", "evaluation": "external_separate",
    "models": 40, "status": "local_post_hoc_not_preregistered",
}


def context(root: Path, background: Path) -> dict:
    bg.verified_alignment(root, background)
    names = ["bib_background_esm", "bib_background_robustness", "bib_external_evaluation",
             "bib_benchmark", "bib_alignments", "feature_extraction"]
    files = [root / f"code/{name}.py" for name in names]
    files.append(root / "docs/bib_revision/background_esm_protocol_20260914.md")
    return {
        "protocol": PROTOCOL,
        "source_sha256": bg.output_hashes(root, files),
        "background_sha256": bg.output_hashes(background, [background / name for name in
                                  ["protocol.json", "prepared.json", "alignment_preflight.json"]]),
        "runtime": bg.context(root)["runtime"],
        "inventory": [{"replicate_seed": seed, "policy": policy, "model": "ESM_LR"}
                      for seed in bg.SEEDS for policy in bg.POLICY_MODES],
    }


def binding(root: Path, background: Path, output: Path) -> dict:
    expected = context(root, background)
    expected["fingerprint"] = primary.object_digest(expected)
    bg.immutable_json(output / "protocol.json", expected)
    return expected


def verify_receipt(output: Path, name: str, required: set[str], fingerprint: str) -> dict:
    receipt = bg.read_json(output / name)
    if receipt.get("status") != "complete" or receipt.get("fingerprint") != fingerprint:
        raise ValueError("Invalid completed-stage identity")
    if set(receipt.get("output_sha256", {})) != required:
        raise ValueError("Completed-stage artifact inventory changed")
    bg.verify_hashes(output, receipt["output_sha256"])
    return receipt


def validate_matrix(matrix: np.ndarray, sequences: list[str], universe: pd.DataFrame) -> None:
    if sequences != universe.sequence.tolist() or len(sequences) != len(set(sequences)):
        raise ValueError("ESM sequence order or unique inventory changed")
    if matrix.shape != (len(universe), 1280) or matrix.dtype != np.float32:
        raise ValueError("ESM shape or dtype changed")
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite ESM features")


def verify_features(root: Path, background: Path, output: Path) -> tuple[dict, np.ndarray]:
    frozen = binding(root, background, output)
    verify_receipt(output, "features_receipt.json",
                   {"features.npz", "embedding_metadata.json", "embedding_cache_verification.json",
                    "embedding_plan.json"}, frozen["fingerprint"])
    universe = pd.read_csv(background / "prepared/universe.csv")
    with np.load(output / "features.npz", allow_pickle=False) as archive:
        if set(archive.files) != {"sequences", "ESM"}:
            raise ValueError("ESM archive inventory changed")
        matrix = archive["ESM"]
        validate_matrix(matrix, archive["sequences"].tolist(), universe)
    metadata = bg.read_json(output / "embedding_metadata.json")
    if metadata.get("revision") != ESM_REVISION or not metadata.get("verification", {}).get("passed"):
        raise ValueError("ESM provenance or cache verification is invalid")
    return frozen, matrix


def prepare(root: Path, background: Path, output: Path) -> dict:
    frozen = binding(root, background, output)
    if (output / "features_receipt.json").exists():
        verify_features(root, background, output)
        return bg.read_json(output / "features_receipt.json")
    unsealed = {path.name for path in output.iterdir()} - {"protocol.json"}
    if unsealed:
        raise ValueError(f"Unsealed embedding artifacts require a separate output version: {sorted(unsealed)}")
    universe = pd.read_csv(background / "prepared/universe.csv")
    sequences = universe.sequence.tolist()
    matrix, metadata = esm_embeddings(sequences, root, output, PROTOCOL["batch_size"])
    validate_matrix(matrix, sequences, universe)
    archive = io.BytesIO()
    np.savez_compressed(archive, sequences=np.asarray(sequences), ESM=matrix)
    bg.immutable_bytes(output / "features.npz", archive.getvalue())
    bg.immutable_json(output / "embedding_metadata.json", metadata)
    receipt = {"status": "complete", "fingerprint": frozen["fingerprint"],
               "n_sequences": len(sequences), "output_sha256": bg.output_hashes(output, [output / name
               for name in ["features.npz", "embedding_metadata.json", "embedding_cache_verification.json",
                            "embedding_plan.json"]])}
    bg.immutable_json(output / "features_receipt.json", receipt)
    verify_features(root, background, output)
    return receipt


def fit_identity(background: Path, identity: dict) -> dict:
    seed, policy = identity["replicate_seed"], identity["policy"]
    return {**identity,
            "cohort_sha256": primary.digest(background / f"prepared/cohorts/{seed}/{policy}.csv"),
            "split_sha256": primary.digest(background / f"splits/{seed}/{policy}.csv")}


def verify_training(root: Path, background: Path, output: Path) -> dict:
    frozen, _ = verify_features(root, background, output)
    training_fingerprint = primary.object_digest({"protocol": frozen["fingerprint"],
                                                  "features": primary.digest(output / "features_receipt.json")})
    required = {"features_receipt.json", "training_inventory.csv"}
    for identity in frozen["inventory"]:
        relative = f"models/{identity['replicate_seed']}/{identity['policy']}/ESM_LR"
        required.update(f"{relative}/{name}" for name in ["model.joblib", "result.json", "receipt.json"])
        if bg.cached_model(output / relative, training_fingerprint, fit_identity(background, identity)) is None:
            raise ValueError("A required ESM model is missing")
    receipt = verify_receipt(output, "training_completion.json", required, training_fingerprint)
    if receipt.get("n_models") != len(frozen["inventory"]):
        raise ValueError("Fitted ESM model count changed")
    return receipt


def train(root: Path, background: Path, output: Path) -> dict:
    frozen, matrix = verify_features(root, background, output)
    if (output / "training_completion.json").exists():
        return verify_training(root, background, output)
    fingerprint = primary.object_digest({"protocol": frozen["fingerprint"],
                                          "features": primary.digest(output / "features_receipt.json")})
    common = pd.read_csv(background / "splits/common.csv")
    generated = [output / "features_receipt.json"]
    results = []
    for identity in frozen["inventory"]:
        seed, policy = identity["replicate_seed"], identity["policy"]
        job = output / f"models/{seed}/{policy}/ESM_LR"
        expected = fit_identity(background, identity)
        record = bg.cached_model(job, fingerprint, expected)
        if record is None:
            frame = pd.read_csv(background / f"prepared/cohorts/{seed}/{policy}.csv")
            projected, splits, audit = bg.project_splits(frame, common)
            if not all(row["feasible"] for row in audit):
                raise ValueError("Infeasible projected ESM split")
            pd.testing.assert_frame_equal(projected, pd.read_csv(background / f"splits/{seed}/{policy}.csv"),
                                          check_dtype=False, check_exact=True)
            estimator, grid, feature_name = primary.make_model("ESM_LR", PROTOCOL["training_seed"], PROTOCOL["threads"])
            if feature_name != "ESM" or grid != {"model__C": PROTOCOL["C"]}:
                raise ValueError("Frozen ESM model definition changed")
            x = matrix[frame.universe_index.to_numpy(dtype=int)]
            search = GridSearchCV(estimator, grid, scoring="average_precision", cv=splits,
                                  refit=True, n_jobs=1, error_score="raise", return_train_score=False)
            started = time.perf_counter()
            with warnings.catch_warnings(), threadpool_limits(limits=PROTOCOL["threads"]):
                warnings.simplefilter("error", ConvergenceWarning)
                search.fit(x, frame.label.to_numpy(dtype=int))
            job.mkdir(parents=True, exist_ok=True)
            temporary = job / "model.joblib.tmp"
            joblib.dump(search.best_estimator_, temporary, compress=3)
            temporary.replace(job / "model.joblib")
            record = {"fingerprint": fingerprint, **expected, "feature_name": "ESM",
                      "n_train": len(frame), "n_features": x.shape[1],
                      "selected_params": search.best_params_, "inner_AP": float(search.best_score_),
                      "candidate_params": search.cv_results_["params"],
                      "candidate_mean_AP": search.cv_results_["mean_test_score"].tolist(),
                      "candidate_std_AP": search.cv_results_["std_test_score"].tolist(),
                      "candidate_fold_AP": [search.cv_results_[f"split{fold}_test_score"].tolist()
                                            for fold in range(PROTOCOL["inner_folds"])],
                      "fit_seconds": time.perf_counter() - started,
                      "model_sha256": primary.digest(job / "model.joblib")}
            bg.immutable_json(job / "result.json", record)
            bg.immutable_json(job / "receipt.json", bg.output_hashes(job, [job / "result.json", job / "model.joblib"]))
            print(f"ESM fitted {seed} {policy} inner AP={record['inner_AP']:.6f}", flush=True)
        else:
            print(f"ESM verified {seed} {policy}", flush=True)
        results.append(record)
        generated.extend(job / name for name in ["result.json", "model.joblib", "receipt.json"])
    columns = ["replicate_seed", "policy", "model", "n_train", "n_features", "inner_AP", "fit_seconds", "model_sha256"]
    bg.immutable_csv(output / "training_inventory.csv", pd.DataFrame([{key: row[key] for key in columns} for row in results]))
    generated.append(output / "training_inventory.csv")
    completion = {"status": "complete", "fingerprint": fingerprint, "n_models": len(results),
                  "external_evaluation": "not_performed", "output_sha256": bg.output_hashes(output, generated)}
    bg.immutable_json(output / "training_completion.json", completion)
    return verify_training(root, background, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "train", "verify"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--background", type=Path, default=bg.DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.resolve() in {args.background.resolve(), (args.root / "results/bib_revision").resolve()}:
        parser.error("ESM extension requires a separate output directory")
    if args.command == "prepare":
        result = prepare(args.root, args.background, args.output)
    elif args.command == "train":
        result = train(args.root, args.background, args.output)
    elif (args.output / "training_completion.json").exists():
        result = verify_training(args.root, args.background, args.output)
    else:
        result, _ = verify_features(args.root, args.background, args.output)
    print({key: value for key, value in result.items() if key not in {"output_sha256", "source_sha256", "inventory"}})


if __name__ == "__main__":
    main()
