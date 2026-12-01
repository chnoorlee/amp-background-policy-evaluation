"""Pinned ESM reconstruction and exact-protocol internal revision analyses."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import bib_benchmark as benchmark
from bib_external_evaluation import ESM_MODEL, ESM_REVISION, mean_pool_residues


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/bib_revision"
OUTPUT = SOURCE / "scientific_reports_revision_20261114/pinned_internal"
HISTORIC_RUN = "3f8be24a7267496e"
SCHEMES = ["random", "sequence70", "sequence40"]
SEEDS = [42, 43, 44]


def validate_historic_context() -> dict:
    context = json.loads((SOURCE / f"runs/{HISTORIC_RUN}/manifest.json").read_text(encoding="utf-8"))
    if benchmark.digest(Path(benchmark.__file__)) != context["runner_sha256"]:
        raise ValueError("Benchmark runner differs from the historical exact protocol")
    if benchmark.versions() != context["runtime"]:
        raise ValueError("Scientific runtime differs from the historical exact protocol")
    return context


def verified_regenerated_vectors() -> tuple[dict[str, np.ndarray], dict]:
    directory = SOURCE / "reuse_control_20261011"
    receipt = json.loads((directory / "features_receipt.json").read_text(encoding="utf-8"))
    if receipt["status"] != "complete" or not receipt["all_regenerated"]:
        raise ValueError("Regenerated feature stage is incomplete")
    binding_path = directory / "protocol_binding.json"
    if benchmark.digest(binding_path) != receipt["binding_sha256"]:
        raise ValueError("Regenerated feature protocol binding changed")
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    pooling_source = Path(mean_pool_residues.__code__.co_filename)
    pooling_hash = benchmark.digest(pooling_source)
    if pooling_hash != binding["source_sha256"]["code/bib_external_evaluation.py"]:
        raise ValueError("Pinned pooling helper source changed")
    for name, expected in receipt["output_sha256"].items():
        if benchmark.digest(directory / name) != expected:
            raise ValueError(f"Regenerated feature changed: {name}")
    metadata = json.loads((directory / "features/embedding_metadata.json").read_text(encoding="utf-8"))
    if metadata["model"] != ESM_MODEL or metadata["revision"] != ESM_REVISION:
        raise ValueError("Regenerated model identity differs")
    if not metadata["all_vectors_regenerated"] or metadata["inherited_vectors"] != 0:
        raise ValueError("Historical vectors must not enter this reconstruction")
    vectors = {}
    for name in ["training", "external"]:
        with np.load(directory / f"features/{name}.npz", allow_pickle=False) as archive:
            sequences = archive["sequences"].tolist()
            matrix = archive["ESM"]
            if matrix.shape != (len(sequences), 1280) or not np.isfinite(matrix).all():
                raise ValueError("Malformed regenerated vectors")
            for sequence, vector in zip(sequences, matrix):
                if sequence in vectors and not np.array_equal(vector, vectors[sequence]):
                    raise ValueError("Regenerated duplicate key has conflicting vectors")
                vectors[sequence] = vector.copy()
    return vectors, {"metadata": metadata, "source_receipt_sha256": benchmark.digest(directory / "features_receipt.json"),
                     "source_output_sha256": receipt["output_sha256"], "pooling_source_sha256": pooling_hash}


def pinned_vectors(sequences: list[str], destination: Path) -> tuple[np.ndarray, dict]:
    """Use only recorded pinned inference vectors, inferring absent sequences."""
    if len(set(sequences)) != len(sequences):
        raise ValueError("Feature request must contain unique sequences")
    if any(not isinstance(s, str) or not 10 <= len(s) <= 100 or not set(s).issubset(benchmark.CANONICAL) for s in sequences):
        raise ValueError("Feature request contains invalid peptide sequences")
    vectors, provenance = verified_regenerated_vectors()
    metadata = provenance["metadata"]
    if metadata["dtype"] != "float32" or metadata["tf32"] or metadata["batch_size"] != 4:
        raise ValueError("Recorded inference settings differ from the frozen pipeline")
    if metadata["pooling"] != "mean_residues_excluding_BOS_EOS_padding":
        raise ValueError("Recorded pooling differs from the frozen pipeline")
    cache_paths = dict.fromkeys([OUTPUT / "pinned_features", OUTPUT / "extra_features/revision_union", destination])
    for cache in cache_paths:
        if not (cache / "receipt.json").exists():
            continue
        prior = json.loads((cache / "receipt.json").read_text(encoding="utf-8"))
        if prior["status"] != "complete" or prior["model"] != ESM_MODEL or prior["revision"] != ESM_REVISION:
            raise ValueError("Revision feature cache identity differs")
        if prior["n_inherited_historical"] != 0 or benchmark.digest(cache / "vectors.npz") != prior["vectors_sha256"]:
            raise ValueError("Revision feature cache changed")
        with np.load(cache / "vectors.npz", allow_pickle=False) as archive:
            keys = archive["sequences"].tolist()
            values = archive["ESM"]
            if values.shape != (len(keys), 1280) or len(set(keys)) != len(keys) or not np.isfinite(values).all():
                raise ValueError("Revision feature cache is malformed")
            for sequence, vector in zip(keys, values):
                if sequence in vectors and not np.array_equal(vector, vectors[sequence]):
                    raise ValueError("Revision feature cache conflicts with recorded pinned source")
                vectors[sequence] = vector.copy()
            if cache.resolve() == destination.resolve() and keys == sequences:
                return values.copy(), prior
        provenance.setdefault("revision_caches", []).append({"path": str(cache.relative_to(ROOT)),
            "receipt_sha256": benchmark.digest(cache / "receipt.json"), "vectors_sha256": prior["vectors_sha256"]})
    missing = sorted(set(sequences) - set(vectors))
    destination.mkdir(parents=True, exist_ok=True)
    inference = None
    if missing:
        import torch
        import transformers
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        from transformers import AutoModel, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("Pinned regeneration requires CUDA")
        if torch.__version__ != metadata["torch"] or transformers.__version__ != metadata["transformers"]:
            raise ValueError("Inference software differs from the pinned regenerated feature source")
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            snapshot = Path(snapshot_download(ESM_MODEL, revision=ESM_REVISION, local_files_only=True,
                             allow_patterns=list(metadata["assets_sha256"])))
        except LocalEntryNotFoundError:
            snapshot = Path(snapshot_download(ESM_MODEL, revision=ESM_REVISION,
                             allow_patterns=list(metadata["assets_sha256"])))
        if snapshot.name != ESM_REVISION:
            raise ValueError("Snapshot revision mismatch")
        asset_hashes = {name: benchmark.digest(snapshot / name) for name in metadata["assets_sha256"]}
        if asset_hashes != metadata["assets_sha256"]:
            raise ValueError("Pinned model or tokenizer asset changed")
        tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
        model = AutoModel.from_pretrained(str(snapshot), local_files_only=True).float().eval().to("cuda")
        inference = {"torch": torch.__version__, "transformers": transformers.__version__,
                     "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                     "assets_sha256": asset_hashes, "batch_size": 4, "dtype": "float32", "tf32": False,
                     "pooling": "mean_residues_excluding_BOS_EOS_padding", "model": ESM_MODEL,
                     "revision": ESM_REVISION}
        context = benchmark.object_digest({"inference": inference, "sequences": missing})
        chunks = destination / "chunks" / context[:16]
        chunks.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(missing), 4):
            batch = missing[start:start + 4]
            path = chunks / f"{start:06d}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as archive:
                    if archive["sequences"].tolist() != batch:
                        raise ValueError("Embedding chunk changed sequence keys")
                    computed = archive["ESM"]
            else:
                encoded = tokenizer(batch, padding=True, truncation=False, return_tensors="pt")
                if encoded["attention_mask"].sum(dim=1).tolist() != [len(s) + 2 for s in batch]:
                    raise ValueError("Tokenizer omitted peptide residues")
                encoded = {name: value.to("cuda") for name, value in encoded.items()}
                with torch.inference_mode():
                    hidden = model(**encoded).last_hidden_state
                    computed = mean_pool_residues(hidden, encoded["attention_mask"]).cpu().numpy().astype(np.float32)
                if computed.shape != (len(batch), 1280) or not np.isfinite(computed).all():
                    raise ValueError("Invalid newly inferred ESM vectors")
                temporary = path.with_suffix(".npz.tmp")
                with temporary.open("wb") as handle:
                    np.savez_compressed(handle, sequences=np.asarray(batch), ESM=computed)
                temporary.replace(path)
            if computed.shape != (len(batch), 1280) or not np.isfinite(computed).all():
                raise ValueError("Invalid newly inferred ESM vectors")
            vectors.update(zip(batch, computed))
            if start % 200 == 0:
                print(f"Pinned inference {start}/{len(missing)}", flush=True)
        del model
        torch.cuda.empty_cache()
    matrix = np.vstack([vectors[s] for s in sequences]).astype(np.float32)
    feature_path = destination / "vectors.npz"
    temporary = feature_path.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, sequences=np.asarray(sequences, dtype=str), ESM=matrix)
    temporary.replace(feature_path)
    receipt = {"status": "complete", "n_requested": len(sequences), "n_reused_pinned": len(sequences) - len(missing),
               "n_newly_inferred": len(missing), "n_inherited_historical": 0, "model": ESM_MODEL,
               "revision": ESM_REVISION, "regenerated_source": provenance, "new_inference": inference,
               "vectors_sha256": benchmark.digest(feature_path), "script_sha256": benchmark.digest(Path(__file__))}
    previous_receipt = destination / "receipt.json"
    if previous_receipt.exists():
        archived = destination / "receipts" / f"{benchmark.digest(previous_receipt)}.json"
        archived.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(previous_receipt, archived)
        receipt["previous_receipt_archive"] = str(archived.relative_to(ROOT))
    benchmark.write_json(destination / "receipt.json", receipt)
    return matrix, receipt


def prepare(output: Path) -> None:
    original_manifest, features, universe = benchmark.prepared_inputs(SOURCE)
    validate_historic_context()
    matrix, feature_receipt = pinned_vectors(universe.sequence.tolist(), output / "pinned_features")
    historical = features["ESM"].astype(np.float64)
    regenerated = matrix.astype(np.float64)
    norms = np.linalg.norm(historical, axis=1)
    relative = np.linalg.norm(historical - regenerated, axis=1) / norms
    cosine = (historical * regenerated).sum(axis=1) / (norms * np.linalg.norm(regenerated, axis=1))
    benchmark.write_csv(output / "embedding_comparison.csv", universe.assign(cosine=cosine, relative_L2_error=relative))
    features["ESM"] = matrix
    destination = output / "prepared"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ["universe.csv", "universe.fasta", *[f"{p}.csv" for p in benchmark.POLICIES]]:
        shutil.copy2(SOURCE / "prepared" / name, destination / name)
    np.savez_compressed(destination / "features.npz", **features)
    manifest = {**original_manifest, "embedding_provenance": "All ESM vectors from pinned recorded inference; no historical vectors reused.",
                "source_prepared_manifest_sha256": benchmark.digest(SOURCE / "prepared/manifest.json"),
                "pinned_feature_receipt_sha256": benchmark.digest(output / "pinned_features/receipt.json"),
                "runtime": benchmark.versions(),
                "prepared_sha256": {p.name: benchmark.digest(p) for p in sorted(destination.iterdir()) if p.suffix in {".csv", ".fasta", ".npz"}}}
    benchmark.write_json(destination / "manifest.json", manifest)
    (output / "alignments").mkdir(parents=True, exist_ok=True)
    for name in ["manifest.json", "edges.tsv", "raw_alignments.tsv"]:
        shutil.copy2(SOURCE / "alignments" / name, output / "alignments" / name)
    benchmark.write_json(output / "preparation_receipt.json", {
        "status": "complete", "n_universe": len(universe), "feature_receipt": feature_receipt,
        "minimum_embedding_cosine": float(cosine.min()), "maximum_relative_L2_error": float(relative.max()),
        "median_relative_L2_error": float(np.median(relative)), "prepared_manifest_sha256": benchmark.digest(destination / "manifest.json"),
        "historic_runner_sha256": json.loads((SOURCE / f"runs/{HISTORIC_RUN}/manifest.json").read_text())["runner_sha256"],
        "current_runner_sha256": benchmark.digest(Path(benchmark.__file__))})


def run(output: Path) -> str:
    validate_historic_context()
    args = argparse.Namespace(output=output, edges=None, schemes=SCHEMES, outer_folds=5, inner_folds=3,
                              threads=4, smoke=False, policies=list(benchmark.POLICIES), seeds=SEEDS,
                              command="run", models=["ESM_LR"])
    run_id = benchmark.run(args)
    benchmark.write_json(output / "run_id.json", {"run_id": run_id})
    return run_id


def analyze(output: Path) -> None:
    historic_context = validate_historic_context()
    run_id = json.loads((output / "run_id.json").read_text())["run_id"]
    new_run = output / "runs" / run_id
    old_run = SOURCE / "runs" / HISTORIC_RUN
    current_context = json.loads((new_run / "manifest.json").read_text(encoding="utf-8"))
    for key in ["runtime", "runner_sha256", "protocol", "outer_folds", "inner_folds", "threads", "smoke"]:
        if current_context[key] != historic_context[key]:
            raise ValueError(f"Pinned run protocol differs for {key}")
    split_checks = []
    for path in sorted((new_run / "splits").glob("*.csv")):
        original = old_run / "splits" / path.name
        same = benchmark.digest(path) == benchmark.digest(original)
        split_checks.append({"file": path.name, "sha256": benchmark.digest(path), "identical": same})
    if len(split_checks) != 36 or not all(r["identical"] for r in split_checks):
        raise ValueError("Pinned rerun changed archived outer split assignments")
    benchmark.write_csv(output / "split_identity.csv", pd.DataFrame(split_checks))
    historical = pd.read_csv(old_run / "seed_metrics.csv")
    historical = historical.loc[historical.model.eq("ESM_LR")].copy()
    current = pd.read_csv(new_run / "seed_metrics.csv")
    if len(current) != 36 or not current.complete.all() or current.smoke.any():
        raise ValueError("Pinned rerun is incomplete")
    n_outer_fits = len(list((new_run / "jobs").glob("*/*/*/ESM_LR/*/result.json")))
    if n_outer_fits != 180:
        raise ValueError("Unexpected number of pinned internal outer fits")
    paired_folds = []
    for path in sorted((new_run / "jobs").glob("*/*/*/ESM_LR/*/result.json")):
        after = json.loads(path.read_text(encoding="utf-8"))
        before = json.loads((old_run / path.relative_to(new_run)).read_text(encoding="utf-8"))
        paired_folds.append({**{key: after[key] for key in ["policy", "scheme", "seed", "model", "fold"]},
            "selected_params_historical": json.dumps(before["selected_params"], sort_keys=True),
            "selected_params_pinned": json.dumps(after["selected_params"], sort_keys=True),
            "selected_params_changed": before["selected_params"] != after["selected_params"],
            "AP_historical": before["metrics"]["AP"], "AP_pinned": after["metrics"]["AP"],
            "inner_AP_historical": before["inner_AP"], "inner_AP_pinned": after["inner_AP"]})
    paired_fold_frame = pd.DataFrame(paired_folds)
    benchmark.write_csv(output / "paired_fold_metrics.csv", paired_fold_frame)
    keys = ["policy", "scheme", "model", "seed"]
    paired = historical.merge(current, on=keys, suffixes=("_historical", "_pinned"), validate="one_to_one")
    for metric in ["AP", "AUROC", "Brier", "F1", "MCC"]:
        paired[f"{metric}_pinned_minus_historical"] = paired[f"{metric}_pinned"] - paired[f"{metric}_historical"]
    benchmark.write_csv(output / "paired_seed_metrics.csv", paired)
    summaries = paired.groupby(["policy", "scheme"], sort=True).agg(
        AP_historical=("AP_historical", "mean"), AP_pinned=("AP_pinned", "mean"),
        AP_difference=("AP_pinned_minus_historical", "mean"),
        AUROC_historical=("AUROC_historical", "mean"), AUROC_pinned=("AUROC_pinned", "mean"))
    benchmark.write_csv(output / "paired_summary.csv", summaries.reset_index())
    contrasts = []
    for scheme in SCHEMES:
        for seed in SEEDS:
            subset = paired.loc[paired.scheme.eq(scheme) & paired.seed.eq(seed)].set_index("policy")
            for metric in ["AP", "AUROC"]:
                original = subset.loc["fully_matched", f"{metric}_historical"] - subset.loc["original_unmatched", f"{metric}_historical"]
                pinned = subset.loc["fully_matched", f"{metric}_pinned"] - subset.loc["original_unmatched", f"{metric}_pinned"]
                contrasts.append({"scheme": scheme, "seed": seed, "metric": metric, "historical_full_minus_unmatched": original,
                                  "pinned_full_minus_unmatched": pinned, "change_in_contrast": pinned - original})
    contrast_frame = pd.DataFrame(contrasts)
    benchmark.write_csv(output / "policy_contrasts.csv", contrast_frame)
    contrast_summary = contrast_frame.groupby(["scheme", "metric"], sort=True).mean(numeric_only=True).drop(columns="seed").reset_index()
    benchmark.write_csv(output / "policy_contrast_summary.csv", contrast_summary)
    comparison = pd.read_csv(output / "embedding_comparison.csv")
    record = {"status": "complete", "run_id": run_id, "n_outer_fits": n_outer_fits, "n_seed_evaluations": 36,
              "n_identical_outer_split_files": len(split_checks), "all_seed_evaluations_complete": True,
              "maximum_absolute_seed_AP_change": float(paired.AP_pinned_minus_historical.abs().max()),
              "maximum_absolute_mean_AP_change": float(summaries.AP_difference.abs().max()),
              "n_changed_outer_hyperparameter_selections": int(paired_fold_frame.selected_params_changed.sum()),
              "minimum_embedding_cosine": float(comparison.cosine.min()),
              "maximum_relative_L2_error": float(comparison.relative_L2_error.max()),
              "limitations": "Same data, splits, learner and hyperparameter grid; reconstruction sensitivity, not independent validation.",
              "runtime": benchmark.versions(), "script_sha256": benchmark.digest(Path(__file__)),
              "outputs_sha256": {p.name: benchmark.digest(p) for p in sorted(output.glob("*.csv"))},
              "run_outputs_sha256": {p.relative_to(output).as_posix(): benchmark.digest(p)
                  for p in sorted(new_run.iterdir()) if p.is_file() and p.suffix in {".csv", ".json"}}}
    lines = ["# Pinned internal reconstruction", "", "All 7,923 primary-cohort ESM vectors originate from the recorded immutable ESM-2 model revision.",
             "The analysis repeats all 180 ESM outer evaluations with the archived 36 outer split files verified byte-identical.",
             "Three-fold inner selection, five-fold outer testing, three seeds and the same logistic-regression grid are unchanged.",
             "This is a representation-reconstruction sensitivity analysis on the same data, not independent biological validation.", "",
             f"Maximum absolute seed-level AP change: {record['maximum_absolute_seed_AP_change']:.9f}.",
             f"Maximum absolute mean AP change: {record['maximum_absolute_mean_AP_change']:.9f}.", "", "## Mean policy AP", "",
             "```csv", summaries.reset_index().to_csv(index=False).strip(), "```", "",
             "## Full minus unmatched contrasts", "", "```csv", contrast_summary.to_csv(index=False).strip(), "```", ""]
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    record["summary_sha256"] = benchmark.digest(output / "summary.md")
    benchmark.write_json(output / "verification.json", record)
    print(json.dumps(record), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "analyze", "all", "extra"])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--sequences", type=Path)
    parser.add_argument("--tag")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.command == "extra":
        if args.sequences is None or args.tag is None or not args.tag.replace("_", "").isalnum():
            parser.error("extra requires --sequences CSV and alphanumeric/underscore --tag")
        sequences = pd.read_csv(args.sequences).sequence.drop_duplicates().tolist()
        pinned_vectors(sequences, output / "extra_features" / args.tag)
    else:
        if args.command in {"prepare", "all"}:
            prepare(output)
        if args.command in {"run", "all"}:
            run(output)
        if args.command in {"analyze", "all"}:
            analyze(output)


if __name__ == "__main__":
    main()
