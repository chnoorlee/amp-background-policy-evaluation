"""Build and execute an isolated, exact-input local research archive.

This runner does not regenerate embeddings or repeat historical database retrieval.
Saved-model deserialization is deliberately absent from the retraining path.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import itertools
import json
import os
import platform
import sys
import time
import warnings
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
REV = Path("results/bib_revision")
OUT = REV / "bmc_reproducibility_20261011"
BG = REV / "background_robustness_20260914"
ESM = REV / "background_esm_20260914_run2"
ASSAY = REV / "assay_transfer_20260914"
TRANSFER = REV / "background_assay_transfer_20260914"
INTERNAL = REV / "runs/3f8be24a7267496e"
EXTERNAL = REV / "external/runs/edf5011484ac5a9b"
SENSITIVITY = REV / "sensitivity/runs/ace7b4a4a4ce34b0"
PINS = {"numpy": "2.4.6", "pandas": "3.0.5", "scipy": "1.18.1",
        "scikit-learn": "1.9.0", "joblib": "1.6.0", "threadpoolctl": "3.6.0",
        "python-dateutil": "2.9.0.post0", "six": "1.17.0", "tzdata": "2026.3",
        "narwhals": "2.25.0", "cloudpickle": "3.1.2"}
SCOPE = """LOCAL EXACT-INPUT RESEARCH ARCHIVE; NOT A PUBLIC DATA RELEASE.
Replays saved predictions and retrains twenty ESM logistic-regression models from
included feature matrices and frozen folds. Historical ESM cache model revision
and APD3/UniProt release dates remain incompletely documented. Embeddings,
sequence-search alignments and historical 900/330 nested fits are not regenerated.
No fitted historical estimators are needed by the replay or fresh retraining.
Raw journal supplements and model weights are not included. Curated measurements
retain source-row references, units and censoring. Redistribution permissions,
author declarations and durable public access remain separate publication gates.
This is isolated local execution by the authors' agent, not external replication.
"""


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def safe_name(name: str) -> str:
    path = PurePosixPath(name)
    if (not name or "\\" in name or ":" in name or path.is_absolute()
            or any(part in {"", ".", ".."} for part in name.split("/"))):
        raise ValueError(f"Unsafe archive name: {name}")
    return name


def inventory(root: Path) -> list[Path]:
    """Explicit reproducibility dependencies, not a recursive workspace snapshot."""
    names = set()
    modules = ("bib_bmc_reproducibility", "bib_benchmark", "bib_alignments",
               "bib_external_evaluation", "bib_assay_transfer", "bib_background_assay_transfer",
               "bib_background_esm", "bib_background_robustness", "bib_screening_utility",
               "bib_matchability_audit", "feature_extraction", "reproducibility_data", "real_data_pipeline")
    names.update(Path(f"code/{name}.py") for name in modules)
    names.add(Path("tests/test_bib_bmc_reproducibility.py"))
    names.update(Path(name) for name in (
        "code/requirements-bib-screening-utility.txt",
        "data/apd3_natural_amps.fasta", "data/uniprot_non_amps_curated.fasta",
        "data/uniprot_non_amps_curated_metadata.json",
        "data/bib_revision/qmap/ampdiffusion_assay_panel.csv",
        "data/bib_revision/qmap/qmap_consensus_unique.csv"))
    for directory in (ASSAY, TRANSFER):
        for sub in ("analysis", "predictions"):
            names.update(p.relative_to(root) for p in (root / directory / sub).glob("*.csv"))
        names.add(directory / "alignments/cohorts.csv")
        names.update(p.relative_to(root) for p in (root / directory).glob("*.json"))
    names.update(p.relative_to(root) for p in (root / ASSAY / "prepared").glob("*.*"))
    for directory in (INTERNAL, EXTERNAL, SENSITIVITY):
        names.update(p.relative_to(root) for p in (root / directory).glob("*.csv"))
        names.update(p.relative_to(root) for p in (root / directory).glob("*.json"))
    names.update(p.relative_to(root) for p in (root / ESM).glob("*.json"))
    names.add(ESM / "features.npz")
    names.add(BG / "prepared/universe.csv")
    names.add(BG / "splits/common.csv")
    for seed, policy in itertools.product(range(1042, 1052), ("original_unmatched", "fully_matched")):
        names.add(BG / f"prepared/cohorts/{seed}/{policy}.csv")
        names.add(BG / f"splits/{seed}/{policy}.csv")
        names.add(ESM / f"models/{seed}/{policy}/ESM_LR/result.json")
    for name in ("original_unmatched", "length_only_matched", "covariate_only_matched", "fully_matched"):
        names.add(Path(f"results/reproducibility/{name}_pairs.csv"))
    for directory in (REV / "screening_utility_20261011", REV / "matchability_audit_20261011"):
        names.update(p.relative_to(root) for p in (root / directory).glob("*.*"))
    for directory in ("generated_matchability", "generated_screening"):
        names.update(p.relative_to(root) for p in (root / "paper/bib_revision" / directory).glob("*.tex"))
    for pattern in ("*.csv", "*.json", "*.md"):
        names.update(p.relative_to(root) for p in (root / "data/bib_revision/external_extension_20260914").glob(pattern))
    names.update(p.relative_to(root) for p in (root / "docs/bib_revision").glob("*protocol*.md"))
    names.add(Path("docs/bib_revision/BMC_REPRODUCIBILITY_20261011.md"))
    result = []
    for name in sorted(names):
        safe_name(name.as_posix())
        path = root / name
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Missing or unsafe dependency: {name}")
        result.append(path)
    return result


def build(root: Path, destination: Path) -> dict:
    if destination.exists():
        raise FileExistsError(destination)
    paths = inventory(root)
    records = [{"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size,
                "sha256": digest(p), "transformation": "none"} for p in paths]
    generated = {
        "REPRODUCIBILITY_SCOPE.txt": SCOPE.encode(),
        "requirements-reproducibility.txt": ("# Python==3.13.9; no system site packages\n" +
           "".join(f"{key}=={value}\n" for key, value in PINS.items())).encode(),
        "README_REPRODUCIBILITY.md": (
            "# Isolated local replay and feature-cache retraining\n\n" + SCOPE +
            "\nFrom the extracted directory, create a clean Python 3.13.9 venv without system site packages.\n"
            "Install `python -m pip install -r requirements-reproducibility.txt`.\n"
            "Run `python code/bib_bmc_reproducibility.py run --root . --output verification`.\n"
            "Pass `--deny-root <original-workspace>` when checking isolation from an existing checkout.\n"
            "Run `python code/bib_bmc_reproducibility.py verify --root .` to check all input hashes.\n"
            "The run refuses a nonempty output directory. It never reads original fitted models.\n"
            "Numeric replay tolerance rtol=1e-10/atol=1e-12; fresh scores rtol=1e-8/atol=1e-10.\n"
        ).encode(),
    }
    for name, content in generated.items():
        records.append({"path": name, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(),
                        "transformation": "generated_metadata"})
    manifest = {"version": 1, "scope": "local_exact_input_replay_and_feature_cache_retrain",
                "python": "3.13.9", "dependencies": PINS, "files": sorted(records, key=lambda r:r["path"]),
                "historical_end_to_end_reproduction": False, "public_redistribution_cleared": False}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in paths:
            archive.write(path, path.relative_to(root).as_posix())
        for name, content in generated.items():
            archive.writestr(name, content)
        archive.writestr("INPUT_MANIFEST.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    result = {"archive": str(destination), "sha256": digest(destination), "members": len(records) + 1,
              "compressed_bytes": destination.stat().st_size, "uncompressed_bytes": sum(r["bytes"] for r in records)}
    destination.with_suffix(".zip.sha256").write_text(f"{result['sha256']}  {destination.name}\n", encoding="ascii")
    return result


def verify(root: Path) -> dict:
    manifest = json.loads((root / "INPUT_MANIFEST.json").read_text(encoding="utf-8"))
    declared = set()
    for row in manifest["files"]:
        name = safe_name(row["path"])
        if name in declared:
            raise ValueError("Duplicate input manifest path")
        declared.add(name)
        path = root / name
        if (not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve())
                or path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]):
            raise ValueError(f"Input mismatch: {name}")
    return {"verified_files": len(declared), "manifest_sha256": digest(root / "INPUT_MANIFEST.json")}


def install_read_audit(root: Path, denied: Path | None) -> set[str]:
    reads: set[str] = set()
    allowed = [root.resolve(), Path(sys.prefix).resolve()]
    denied = None if denied is None else denied.resolve()
    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if denied and path.is_relative_to(denied) and not any(path.is_relative_to(p) for p in allowed):
            raise PermissionError(f"Original workspace access rejected: {path}")
        if path.is_relative_to(root):
            reads.add(path.relative_to(root).as_posix())
    sys.addaudithook(audit)
    return reads


def compare_frame(actual, expected_path: Path, output: Path) -> dict:
    import pandas as pd
    # Roundtrip matches the historical CSV serialization contract.
    serialized = actual.to_csv(index=False)
    reloaded = pd.read_csv(io.StringIO(serialized))
    expected = pd.read_csv(expected_path)
    pd.testing.assert_frame_equal(reloaded, expected, check_dtype=False,
                                  check_exact=False, rtol=1e-10, atol=1e-12)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(serialized, encoding="utf-8")
    return {"reference": str(expected_path.relative_to(ROOT)), "rows": len(actual), "columns": len(actual.columns),
            "reference_sha256": digest(expected_path), "recomputed_sha256": digest(output), "status": "passed"}


def scalar_equal(actual, expected) -> bool:
    """Keep missing estimates missing, and compare reasons without coercion."""
    import numpy as np
    import pandas as pd
    if pd.isna(actual) or pd.isna(expected):
        return bool(pd.isna(actual) and pd.isna(expected))
    if isinstance(actual, str) or isinstance(expected, str):
        return actual == expected
    return bool(np.isclose(actual, expected, rtol=1e-10, atol=1e-12))


def replay_internal(root: Path, output: Path, relative: Path) -> list[dict]:
    import numpy as np
    import pandas as pd
    import bib_benchmark as benchmark
    predictions = pd.read_csv(root / relative / "oof_predictions.csv")
    reference = pd.read_csv(root / relative / "seed_metrics.csv")
    keys = ["policy", "scheme", "model", "seed"]
    expected = reference.set_index(keys)
    fold_expected = pd.read_csv(root / relative / "fold_metrics.csv").set_index(keys + ["fold"])
    if not fold_expected.index.is_unique:
        raise ValueError("Duplicate fold metric inventory")
    observed, observed_folds, rows, fold_rows = set(), set(), [], []
    for key, frame in predictions.groupby(keys, sort=True):
        if len(frame) != 3538 or frame.sequence_id.duplicated().any() or set(frame.fold) != set(range(5)):
            raise ValueError(f"Incomplete OOF series: {key}")
        actual = benchmark.metrics(frame.label.to_numpy(), frame.probability.to_numpy())
        for name, score in actual.items():
            if not np.isclose(score, expected.loc[key, name], atol=1e-12, rtol=1e-10):
                raise ValueError(f"OOF metric mismatch: {key} {name}")
        within = []
        for fold, part in frame.groupby("fold", sort=True):
            fold_key = (*key, fold)
            fold_metrics = benchmark.metrics(part.label.to_numpy(), part.probability.to_numpy())
            if key[2].endswith("_LR"):
                # The LR fits used float32 features and returned float32 scores;
                # restore that dtype when reproducing their original fold Brier.
                fold_metrics["Brier"] = float(benchmark.brier_score_loss(part.label, part.probability.to_numpy(dtype=np.float32)))
            for name, score in fold_metrics.items():
                if not np.isclose(score, fold_expected.loc[fold_key, name], rtol=1e-10, atol=1e-12):
                    raise ValueError(f"Fold metric mismatch: {fold_key} {name}")
            observed_folds.add(fold_key)
            within.append((len(part), fold_metrics))
            fold_rows.append({**dict(zip(keys + ["fold"], fold_key)), **fold_metrics})
        for metric in ("AP", "AUROC"):
            for suffix, value in (("macro", np.mean([m[metric] for _, m in within])),
                                  ("weighted", np.average([m[metric] for _, m in within], weights=[n for n, _ in within]))):
                column = f"{metric}_within_fold_{suffix}"
                if column in expected.columns and not np.isclose(value, expected.loc[key, column], rtol=1e-10, atol=1e-12):
                    raise ValueError(f"Within-fold sensitivity mismatch: {key} {column}")
        observed.add(key)
        rows.append({**dict(zip(keys, key)), **actual})
    if observed != set(expected.index) or observed_folds != set(fold_expected.index) or not reference.set_index(keys).index.is_unique:
        raise ValueError("OOF inventory mismatch")
    path = output / ("sensitivity_recomputed.csv" if relative == SENSITIVITY else "internal_recomputed.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    pd.DataFrame(fold_rows).to_csv(path.with_name(path.stem + "_folds.csv"), index=False)
    return [{"reference": (relative / "seed_metrics.csv").as_posix(), "status": "passed",
             "series": len(rows), "folds": len(fold_rows), "prediction_rows": len(predictions), "metrics_per_series": 7,
             "fold_brier_dtype": "float32_for_LR_original_dtype_else_float64",
             "recomputed_sha256": digest(path)}]


def replay_external_baseline(root: Path, output: Path) -> list[dict]:
    import numpy as np
    import pandas as pd
    import bib_external_evaluation as external
    import bib_benchmark as benchmark
    assay, qmap, _ = external.source_frames(root)
    predictions = pd.read_csv(root / EXTERNAL / "probabilities.csv")
    cohorts = pd.read_csv(root / EXTERNAL / "cohort_membership.csv")
    values = pd.read_csv(root / EXTERNAL / "endpoint_metrics.csv")
    pairs = pd.read_csv(root / EXTERNAL / "paired_bootstrap.csv")
    keys = ["dataset", "endpoint", "threshold", "filter", "model", "policy"]
    pair_keys = keys[:-1] + ["metric"]
    indexed, indexed_pairs = values.set_index(keys), pairs.set_index(pair_keys)
    if not indexed.index.is_unique or not indexed_pairs.index.is_unique:
        raise ValueError("Duplicate baseline endpoint inventory")
    rows, contrast_rows = [], []
    for endpoint, source in external.endpoint_frames(assay, qmap):
        source = source.merge(cohorts, on="sequence", validate="many_to_one")
        for filter_name, model in itertools.product(external.EXTERNAL_PROTOCOL["filters"], benchmark.MODELS):
            selected = source.loc[source[filter_name]]
            scored = selected.merge(predictions.loc[predictions.model.eq(model), ["sequence", "probability", "policy"]],
                                    on="sequence", validate="one_to_many")
            for policy in benchmark.POLICIES:
                key = (endpoint["dataset"], endpoint["endpoint"], endpoint["threshold"], filter_name, model, policy)
                result = external.endpoint_scores(scored.loc[scored.policy.eq(policy)])
                for name, score in result.items():
                    if name in indexed.columns and not scalar_equal(score, indexed.loc[key, name]):
                        raise ValueError(f"Baseline endpoint disagreement: {key} {name}")
                rows.append({**dict(zip(keys, key)), **result})
            if endpoint["primary"]:
                paired = scored.pivot(index="sequence", columns="policy", values="probability").reset_index()
                paired = paired.merge(selected[["sequence", "label"]], on="sequence", validate="one_to_one")
                for result in external.bootstrap_policy_contrast(paired):
                    key = (endpoint["dataset"], endpoint["endpoint"], endpoint["threshold"], filter_name, model, result["metric"])
                    for name in ("point_difference", "lower_95", "upper_95", "valid_replicates"):
                        if not scalar_equal(result[name], indexed_pairs.loc[key, name]):
                            raise ValueError(f"Baseline interval disagreement: {key} {name}")
                    contrast_rows.append({**dict(zip(pair_keys, key)), **result})
    if set(pd.DataFrame(rows).set_index(keys).index) != set(indexed.index) or set(pd.DataFrame(contrast_rows).set_index(pair_keys).index) != set(indexed_pairs.index):
        raise ValueError("Baseline endpoint grid mismatch")
    for name, data in (("baseline_external_metrics", rows), ("baseline_external_contrasts", contrast_rows)):
        pd.DataFrame(data).to_csv(output / f"{name}.csv", index=False)
    return [{"reference": EXTERNAL.as_posix(), "status": "passed", "endpoint_rows": len(rows), "contrast_rows": len(contrast_rows)}]


def replay(root: Path, output: Path) -> list[dict]:
    import pandas as pd
    import bib_assay_transfer as assay
    import bib_background_assay_transfer as transfer
    import bib_screening_utility as screening
    import bib_matchability_audit as matchability
    results = []
    for name, relative in (("internal", INTERNAL), ("sensitivity", SENSITIVITY)):
        print(f"Replaying {name}", flush=True)
        results += replay_internal(root, output, relative)
    print("Replaying original external baseline", flush=True)
    results += replay_external_baseline(root, output)
    measurements = assay.validate_measurements(pd.read_csv(root / ASSAY / "prepared/measurements.csv", keep_default_na=False))
    universe = pd.read_csv(root / ASSAY / "prepared/universe.csv")
    for relative, module, names in (
        (ASSAY, assay, ("endpoint_metrics", "paired_component_contrasts", "endpoint_membership")),
        (TRANSFER, transfer, ("endpoint_metrics", "individual_contrasts", "construction_summary", "endpoint_membership"))):
        print(f"Replaying {relative.name}", flush=True)
        cohorts = pd.read_csv(root / relative / "alignments/cohorts.csv")
        predictions = pd.read_csv(root / relative / "predictions/probabilities.csv")
        module.validate_predictions(predictions, universe)
        tables = module.endpoint_tables(measurements, cohorts, predictions)
        if len(tables) != len(names):
            raise ValueError("Transfer table inventory changed")
        for name, table in zip(names, tables):
            results.append(compare_frame(table, root / relative / f"analysis/{name}.csv", output / relative.name / f"{name}.csv"))
    print("Replaying screening utility", flush=True)
    tables = screening.analyze(pd.read_csv(root / TRANSFER / "analysis/endpoint_membership.csv"),
                               pd.read_csv(root / TRANSFER / "predictions/probabilities.csv"))
    for name in screening.TABLE_NAMES:
        results.append(compare_frame(tables[name], root / screening.OUTPUT / f"{name}.csv", output / "screening" / f"{name}.csv"))
    print("Reconstructing matchability from exact FASTA snapshots", flush=True)
    verified = matchability.verify(root)
    results.append({"reference": matchability.OUTPUT.as_posix(), "status": "passed", "counts": verified["counts"], "output_files": verified["output_files"]})
    return results


def retrain(root: Path, output: Path) -> dict:
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.model_selection import GridSearchCV
    from threadpoolctl import threadpool_limits
    import bib_benchmark as benchmark
    import bib_background_robustness as background
    import bib_background_esm as esm
    universe = pd.read_csv(root / BG / "prepared/universe.csv")
    with np.load(root / ESM / "features.npz", allow_pickle=False) as archive:
        matrix = archive["ESM"]
        esm.validate_matrix(matrix, archive["sequences"].tolist(), universe)
    with np.load(root / ASSAY / "prepared/features.npz", allow_pickle=False) as archive:
        x_external = archive["ESM"]
    external_universe = pd.read_csv(root / ASSAY / "prepared/universe.csv")
    if x_external.shape != (len(external_universe), 1280):
        raise ValueError("External feature shape mismatch")
    common = pd.read_csv(root / BG / "splits/common.csv")
    historical = pd.read_csv(root / TRANSFER / "predictions/probabilities.csv")
    records, prediction_frames = [], []
    for seed, policy in itertools.product(range(1042, 1052), ("original_unmatched", "fully_matched")):
        frame = pd.read_csv(root / BG / f"prepared/cohorts/{seed}/{policy}.csv")
        projected, splits, audit = background.project_splits(frame, common)
        if not all(row["feasible"] for row in audit):
            raise ValueError("Infeasible fixed split")
        pd.testing.assert_frame_equal(projected, pd.read_csv(root / BG / f"splits/{seed}/{policy}.csv"), check_dtype=False, check_exact=True)
        indices = frame.universe_index.to_numpy(dtype=int)
        if not frame.sequence.reset_index(drop=True).equals(universe.iloc[indices].sequence.reset_index(drop=True)):
            raise ValueError("Training sequence-to-feature index mismatch")
        estimator, grid, feature = benchmark.make_model("ESM_LR", 42, 4)
        if feature != "ESM" or grid != {"model__C": [0.01, 0.1, 1.0]}:
            raise ValueError("Frozen model configuration changed")
        started = time.perf_counter()
        search = GridSearchCV(estimator, grid, scoring="average_precision", cv=splits, refit=True, n_jobs=1, error_score="raise")
        with warnings.catch_warnings(), threadpool_limits(limits=4):
            warnings.simplefilter("error", ConvergenceWarning)
            search.fit(matrix[indices], frame.label.to_numpy(dtype=int))
            scores = search.predict_proba(x_external)[:, 1]
        reference = json.loads((root / ESM / f"models/{seed}/{policy}/ESM_LR/result.json").read_text(encoding="utf-8"))
        if search.best_params_ != reference["selected_params"]:
            raise ValueError("Selected hyperparameter changed")
        np.testing.assert_allclose(search.cv_results_["mean_test_score"], reference["candidate_mean_AP"], rtol=1e-10, atol=1e-12)
        previous = historical.loc[historical.replicate_seed.eq(seed) & historical.policy.eq(policy) & historical.model.eq("ESM_LR")]
        if previous.sequence_id.duplicated().any():
            raise ValueError("Duplicate reference prediction")
        previous = external_universe[["sequence_id", "sequence"]].merge(previous, on=["sequence_id", "sequence"], validate="one_to_one")
        if len(previous) != len(external_universe):
            raise ValueError("Missing historical external prediction")
        serialized_scores = pd.read_csv(io.StringIO(pd.DataFrame({"probability": scores}).to_csv(index=False))).probability.to_numpy()
        np.testing.assert_allclose(serialized_scores, previous.probability.to_numpy(), rtol=1e-8, atol=1e-10)
        job = output / f"models/{seed}/{policy}"
        job.mkdir(parents=True)
        joblib.dump(search.best_estimator_, job / "model.joblib", compress=3)
        record = {"seed": seed, "policy": policy, "n_train": len(frame), "n_external": len(scores),
                  "selected_C": search.best_params_["model__C"], "inner_AP": float(search.best_score_),
                  "max_abs_prediction_difference": float(np.max(np.abs(serialized_scores - previous.probability.to_numpy()))),
                  "prediction_comparison": "identical_CSV_serialization_then_numeric_comparison",
                  "max_raw_float_to_CSV_difference": float(np.max(np.abs(scores - previous.probability.to_numpy()))),
                  "fit_seconds": time.perf_counter() - started, "model_sha256": digest(job / "model.joblib"), "status": "passed"}
        write_json(job / "result.json", record)
        records.append(record)
        predictions = external_universe[["sequence_id", "sequence"]].copy()
        predictions["replicate_seed"], predictions["policy"], predictions["model"], predictions["probability"] = seed, policy, "ESM_LR", scores
        prediction_frames.append(predictions)
        print(f"Fresh fit {seed} {policy}; max score difference {record['max_abs_prediction_difference']:.3g}", flush=True)
    pd.DataFrame(records).to_csv(output / "retraining_comparison.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(output / "fresh_predictions.csv", index=False)
    return {"status": "passed", "models_freshly_fitted": len(records), "historical_estimators_loaded": False,
            "embeddings_regenerated": False, "sequence_alignments_regenerated": False,
            "historical_end_to_end_reproduction": False, "core_comparison": "full_vs_unmatched_ESM_all_ten_constructions",
            "max_abs_prediction_difference": max(r["max_abs_prediction_difference"] for r in records)}


def run(root: Path, output: Path, denied: Path | None) -> dict:
    root, output = root.resolve(), output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new empty verification directory")
    if Path(__file__).resolve() != root / "code/bib_bmc_reproducibility.py":
        raise ValueError("Execute the runner inside the extracted archive, not the original checkout")
    output.mkdir(parents=True, exist_ok=True)
    reads = install_read_audit(root, denied)
    receipt = {"status": "running", "command": sys.argv, "platform": platform.platform(),
               "python": platform.python_version(), "executable": sys.executable,
               "system_site_packages": sys.prefix == sys.base_prefix,
               "dependencies": {name: importlib.metadata.version(name) for name in PINS},
               "original_workspace_guard_enabled": denied is not None,
               "publication_readiness_claimed": False}
    try:
        if receipt["python"] != "3.13.9" or receipt["dependencies"] != PINS:
            raise ValueError("Environment does not match declared exact dependency versions")
        config = Path(sys.prefix) / "pyvenv.cfg"
        if not config.is_file() or "include-system-site-packages = false" not in config.read_text(encoding="utf-8").lower():
            raise ValueError("Use an isolated virtual environment without system packages")
        receipt["system_site_packages"] = False
        receipt["inputs"] = verify(root)
        receipt["tables"] = replay(root, output)
        write_json(output / "replay_receipt.json", receipt)
        receipt["retraining"] = retrain(root, output)
        receipt["status"] = "passed"
    except Exception as error:
        receipt["status"] = "failed"
        receipt["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        receipt["archive_paths_opened"] = sorted(reads)
        write_json(output / "execution_receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "build", "verify", "run"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--deny-root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "plan":
        paths = inventory(root)
        result = {"files": len(paths), "bytes": sum(p.stat().st_size for p in paths),
                  "largest": sorted([{"path":p.relative_to(root).as_posix(), "bytes":p.stat().st_size} for p in paths], key=lambda r:r["bytes"], reverse=True)[:10]}
    elif args.command == "build":
        result = build(root, args.output or root / "dist/BMC_reproducibility_20261011.zip")
    elif args.command == "verify":
        result = verify(root)
    else:
        result = run(root, args.output or root / "verification", args.deny_root)
    print(json.dumps({k:v for k,v in result.items() if k not in {"archive_paths_opened", "tables"}}, indent=2))


if __name__ == "__main__":
    main()
