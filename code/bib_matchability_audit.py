"""Audit which APD3 positives enter the frozen matched-background benchmark."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pandas as pd

import reproducibility_data as reproducibility


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("results/bib_revision/matchability_audit_20261011")
GENERATED = Path("paper/bib_revision/generated_matchability")
SEED = 42
MAX_PAIRS = 3000

EXPECTED_SOURCE_SHA256 = {
    "data/apd3_natural_amps.fasta": "b2d30bbbe57a383220d5fa68fda5a73728d2345f88585a78aa5f9e9546cd3d66",
    "data/uniprot_non_amps_curated.fasta": "7a89d4a9954df2bfe47dc2b466e018afb7a71c37fc3be10dd0001cd7f942bde5",
    "code/reproducibility_data.py": "40721d36bec54c6b51d1e471a8b3567f456cad737121d71b1a7a55d6da30f599",
    "code/feature_extraction.py": "a475c2edd17f2b7d62cee9ac9630464e8f2b9ddc36b1782c684b0aba3c092136",
    "code/real_data_pipeline.py": "1099f5aced5dccc5ac0cbaaf281dff89bcc2714baf9ee308189e41e6e296918d",
}

EXPECTED_FROZEN_OUTPUT_SHA256 = {
    "results/reproducibility/original_unmatched_pairs.csv": "43a3f4893721b93ad9feb40f71c9d8cd1b2b9e79b37da2df61d40bd86094ddfd",
    "results/reproducibility/length_only_matched_pairs.csv": "33c1f6e270e13220c262754720d03422b7d09a77084704d7559ace03c6aba77d",
    "results/reproducibility/covariate_only_matched_pairs.csv": "cf9fb210d164b0d11999fd356297427e2356fe029244bd1e16e806fd471adc7c",
    "results/reproducibility/fully_matched_pairs.csv": "987a45e20e0e18d9ea22046fec8be1e325fa96751b7ef5cb4f3e4ded97a2529b",
}

EXPECTED_COUNTS = {
    "apd3_pool": 3127,
    "nonamp_pool": 35861,
    "sampled": 3000,
    "common_retained": 1769,
    "sampled_excluded": 1231,
    "not_sampled": 127,
}

GROUPS = ("common_retained", "sampled_excluded", "not_sampled")
VARIABLES = ("length", "net_charge", "mean_hydrophobicity", "full_candidate_degree")
PAIR_FILES = {
    "original_unmatched": "results/reproducibility/original_unmatched_pairs.csv",
    "length_only_matched": "results/reproducibility/length_only_matched_pairs.csv",
    "covariate_only_matched": "results/reproducibility/covariate_only_matched_pairs.csv",
    "fully_matched": "results/reproducibility/fully_matched_pairs.csv",
}


class AuditResult(TypedDict):
    membership: pd.DataFrame
    group_summary: pd.DataFrame
    candidate_support_summary: pd.DataFrame
    standardized_differences: pd.DataFrame
    latex: str
    observed_counts: dict[str, int]
    support_counts: dict[str, dict[str, int]]
    builder_metadata: dict[str, Any]


def sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _require_equal(observed: object, expected: object, description: str) -> None:
    if observed != expected:
        raise ValueError(f"{description}: expected {expected!r}, found {observed!r}")


def verify_expected_hashes(
    root: Path, expected: dict[str, str], description: str
) -> None:
    for relative, expected_hash in expected.items():
        path = root / relative
        if not path.is_file():
            raise ValueError(f"{description} missing: {relative}")
        observed_hash = sha256(path)
        if observed_hash != expected_hash:
            raise ValueError(
                f"{description} hash changed: {relative}; expected {expected_hash}, found {observed_hash}"
            )


def full_candidate_degrees(
    positives: pd.DataFrame, nonamps: pd.DataFrame
) -> np.ndarray:
    """Count pre-allocation negative candidates inside all three fixed calipers."""
    required = {"length", "net_charge", "mean_hydrophobicity"}
    for name, frame in (("positives", positives), ("nonamps", nonamps)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"{name} missing candidate-degree columns: {sorted(missing)}"
            )
    lengths = nonamps["length"].to_numpy(dtype=float)
    charges = nonamps["net_charge"].to_numpy(dtype=float)
    hydrophobicities = nonamps["mean_hydrophobicity"].to_numpy(dtype=float)
    counts = []
    for _, positive in positives.iterrows():
        mask = reproducibility._candidate_mask(
            positive, lengths, charges, hydrophobicities, mode="full"
        )
        counts.append(int(mask.sum()))
    return np.asarray(counts, dtype=np.int64)


def build_membership(
    amp_pool: pd.DataFrame,
    sampled_pool_indices: np.ndarray,
    retained_sample_orders: set[int],
    candidate_degrees: np.ndarray,
) -> pd.DataFrame:
    """Create mutually exclusive retained, sampled-excluded and unsampled groups."""
    if len(candidate_degrees) != len(amp_pool):
        raise ValueError("Candidate-degree vector does not cover the APD3 pool")
    sampled_pool_indices = np.asarray(sampled_pool_indices, dtype=np.int64)
    if len(set(sampled_pool_indices.tolist())) != len(sampled_pool_indices):
        raise ValueError("Sampled APD3 pool indices are not unique")
    if (sampled_pool_indices < 0).any() or (
        sampled_pool_indices >= len(amp_pool)
    ).any():
        raise ValueError("Sampled APD3 pool index is out of range")
    if not retained_sample_orders.issubset(set(range(len(sampled_pool_indices)))):
        raise ValueError("Retained sample order is outside the sampled draw")

    order_by_pool = {
        int(pool_index): order for order, pool_index in enumerate(sampled_pool_indices)
    }
    membership = amp_pool.reset_index(drop=True).copy()
    membership.insert(0, "apd3_pool_index", np.arange(len(membership), dtype=np.int64))
    membership["sample_order"] = (
        membership["apd3_pool_index"].map(order_by_pool).fillna(-1).astype(int)
    )
    membership["sampled"] = membership["sample_order"].ge(0)
    membership["common_retained"] = membership["sample_order"].isin(
        retained_sample_orders
    )
    membership["group"] = np.select(
        [membership["common_retained"], membership["sampled"]],
        ["common_retained", "sampled_excluded"],
        default="not_sampled",
    )
    membership["sequence_sha256"] = membership["sequence"].map(
        lambda sequence: hashlib.sha256(sequence.encode("ascii")).hexdigest()
    )
    membership["full_candidate_degree"] = np.asarray(candidate_degrees, dtype=np.int64)
    membership["full_candidate_available"] = membership["full_candidate_degree"].gt(0)
    if membership["sequence_sha256"].duplicated().any():
        raise ValueError("APD3 membership contains duplicate sequence identities")
    if (membership["common_retained"] & ~membership["sampled"]).any():
        raise ValueError("A retained APD3 positive is not in the sampled draw")
    columns = [
        "apd3_pool_index",
        "sample_order",
        "sequence_sha256",
        "group",
        "sampled",
        "common_retained",
        "length",
        "net_charge",
        "mean_hydrophobicity",
        "full_candidate_degree",
        "full_candidate_available",
    ]
    return membership.loc[:, columns]


def summarize_groups(membership: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    for variable in VARIABLES:
        for group in GROUPS:
            values = membership.loc[membership["group"].eq(group), variable].astype(
                float
            )
            if values.empty or not np.isfinite(values).all():
                raise ValueError(f"Invalid values for {group}/{variable}")
            q1, median, q3 = values.quantile([0.25, 0.5, 0.75]).tolist()
            summary_rows.append(
                {
                    "variable": variable,
                    "group": group,
                    "n": int(len(values)),
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)),
                    "median": float(median),
                    "q1": float(q1),
                    "q3": float(q3),
                    "iqr": float(q3 - q1),
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                }
            )
    summary = pd.DataFrame(summary_rows)

    contrast_rows = []
    contrasts = (
        ("common_retained", "sampled_excluded"),
        ("common_retained", "not_sampled"),
        ("sampled_excluded", "not_sampled"),
    )
    for variable in VARIABLES:
        for group_a, group_b in contrasts:
            a = membership.loc[membership["group"].eq(group_a), variable].astype(float)
            b = membership.loc[membership["group"].eq(group_b), variable].astype(float)
            pooled_sd = float(np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0))
            mean_difference = float(a.mean() - b.mean())
            if pooled_sd == 0:
                smd = 0.0 if mean_difference == 0 else float("nan")
            else:
                smd = mean_difference / pooled_sd
            contrast_rows.append(
                {
                    "variable": variable,
                    "contrast": f"{group_a}_minus_{group_b}",
                    "group_a": group_a,
                    "group_b": group_b,
                    "n_a": int(len(a)),
                    "n_b": int(len(b)),
                    "mean_difference": mean_difference,
                    "pooled_sd": pooled_sd,
                    "standardized_mean_difference": float(smd),
                    "absolute_standardized_mean_difference": float(abs(smd)),
                }
            )
    return summary, pd.DataFrame(contrast_rows)


def _format_value(variable: str, value: float) -> str:
    digits = 3 if variable == "mean_hydrophobicity" else 2
    return f"{value:.{digits}f}"


def candidate_support_summary(membership: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group in GROUPS:
        values = membership.loc[membership["group"].eq(group), "full_candidate_degree"]
        if values.empty:
            raise ValueError(f"Missing membership group: {group}")
        zero = int(values.eq(0).sum())
        positive = int(values.gt(0).sum())
        rows.append(
            {
                "group": group,
                "n": int(len(values)),
                "zero_candidates": zero,
                "one_or_more_candidates": positive,
                "zero_candidate_percent": 100.0 * zero / len(values),
                "one_or_more_candidate_percent": 100.0 * positive / len(values),
            }
        )
    return pd.DataFrame(rows)


def latex_table(
    summary: pd.DataFrame, contrasts: pd.DataFrame, support_summary: pd.DataFrame
) -> str:
    labels = {
        "length": "Length (residues)",
        "net_charge": "Net charge",
        "mean_hydrophobicity": "Mean hydrophobicity",
        "full_candidate_degree": "Full-window candidate degree",
    }
    indexed = summary.set_index(["variable", "group"])
    primary = contrasts.loc[
        contrasts["contrast"].eq("common_retained_minus_sampled_excluded")
    ].set_index("variable")
    retained_n = int(indexed.loc[("length", "common_retained"), "n"])
    excluded_n = int(indexed.loc[("length", "sampled_excluded"), "n"])
    rows = []
    for variable in VARIABLES:
        retained = indexed.loc[(variable, "common_retained")]
        excluded = indexed.loc[(variable, "sampled_excluded")]
        retained_text = (
            f"{_format_value(variable, retained['mean'])} ({_format_value(variable, retained['sd'])}); "
            f"{_format_value(variable, retained['median'])} "
            f"[{_format_value(variable, retained['q1'])}, {_format_value(variable, retained['q3'])}]"
        )
        excluded_text = (
            f"{_format_value(variable, excluded['mean'])} ({_format_value(variable, excluded['sd'])}); "
            f"{_format_value(variable, excluded['median'])} "
            f"[{_format_value(variable, excluded['q1'])}, {_format_value(variable, excluded['q3'])}]"
        )
        smd = primary.loc[variable, "standardized_mean_difference"]
        rows.append(
            f"{labels[variable]} & {retained_text} & {excluded_text} & {smd:.3f} \\\\"
        )
    support = support_summary.set_index("group")
    retained_support = support.loc["common_retained"]
    excluded_support = support.loc["sampled_excluded"]
    rows.extend(
        [
            "Zero static candidates, n (\\%) & "
            f"{int(retained_support['zero_candidates'])} ({retained_support['zero_candidate_percent']:.1f}\\%) & "
            f"{int(excluded_support['zero_candidates'])} ({excluded_support['zero_candidate_percent']:.1f}\\%) & -- "
            + r"\\",
            "Static candidate(s), but no unique allocation, n (\\%) & "
            r"0 (0.0\%) & "
            f"{int(excluded_support['one_or_more_candidates'])} "
            f"({excluded_support['one_or_more_candidate_percent']:.1f}\\%) & -- "
            + r"\\",
        ]
    )
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Descriptive matchability audit for the frozen seed-42 APD3 draw. Cells report mean (SD); median [Q1, Q3]. Candidate degree is the number of curated UniProt non-AMPs inside all three fixed calipers before without-replacement allocation. Among the 1,231 sampled exclusions, 179 had zero static candidates, whereas 1,052 had at least one static candidate but did not receive a unique negative under the greedy without-replacement allocation; the latter are not intrinsically unmatched by the calipers. The standardized mean difference (SMD) is common retained minus sampled excluded, divided by the square root of their mean variance. These contrasts diagnose the evaluated subset and do not establish causal effects or population representativeness.}",
        r"\label{tab:matchability-audit}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        f"Characteristic & Common retained ($n={retained_n}$) & Sampled excluded ($n={excluded_n}$) & SMD "
        + r"\\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def _assert_pair_table_matches_frozen(
    root: Path, policy: str, reconstructed: pd.DataFrame
) -> None:
    frozen = pd.read_csv(root / PAIR_FILES[policy])
    try:
        pd.testing.assert_frame_equal(
            reconstructed.reset_index(drop=True),
            frozen.reset_index(drop=True),
            check_dtype=False,
            check_exact=False,
            rtol=0,
            atol=1e-15,
        )
    except AssertionError as error:
        raise ValueError(
            f"Reconstructed {policy} pair table differs from frozen output"
        ) from error


def reconstruct(root: Path) -> AuditResult:
    verify_expected_hashes(
        root, EXPECTED_SOURCE_SHA256, "Source or procedure dependency"
    )
    verify_expected_hashes(
        root, EXPECTED_FROZEN_OUTPUT_SHA256, "Frozen procedure output"
    )
    amp_pool, nonamp_pool = reproducibility.load_amp_nonamp_frames(root / "data")
    matched = reproducibility.build_matched_negative_benchmarks(
        root / "data", seed=SEED, max_pairs=MAX_PAIRS
    )
    for policy, pair_table in matched["pair_tables"].items():
        _assert_pair_table_matches_frozen(root, policy, pair_table)

    metadata = matched["metadata"]
    _require_equal(len(amp_pool), EXPECTED_COUNTS["apd3_pool"], "APD3 pool count")
    _require_equal(
        len(nonamp_pool), EXPECTED_COUNTS["nonamp_pool"], "Non-AMP pool count"
    )
    _require_equal(
        metadata["initial_amp_subset"], EXPECTED_COUNTS["sampled"], "Sampled count"
    )
    _require_equal(
        metadata["comparable_amp_subset_after_full_match"],
        EXPECTED_COUNTS["common_retained"],
        "Full-match retained count",
    )
    _require_equal(
        metadata["common_pairs_across_all_benchmarks"],
        EXPECTED_COUNTS["common_retained"],
        "Common retained count",
    )
    _require_equal(
        metadata["match_windows"], reproducibility.MATCH_WINDOWS, "Matching windows"
    )

    rng = np.random.default_rng(SEED)
    sampled_pool_indices = rng.permutation(len(amp_pool))[:MAX_PAIRS]
    sampled = amp_pool.iloc[sampled_pool_indices].reset_index(drop=True)
    sampled["amp_index"] = np.arange(len(sampled), dtype=int)
    retained_sets = [
        set(table["amp_index"].astype(int)) for table in matched["pair_tables"].values()
    ]
    retained_sample_orders = set.intersection(*retained_sets)
    _require_equal(
        len(retained_sample_orders),
        EXPECTED_COUNTS["common_retained"],
        "Retained identity count",
    )
    for policy, table in matched["pair_tables"].items():
        observed = table.set_index("amp_index")["amp_sequence"].to_dict()
        expected = (
            sampled.set_index("amp_index").loc[list(observed), "sequence"].to_dict()
        )
        _require_equal(observed, expected, f"{policy} AMP identity mapping")

    degrees = full_candidate_degrees(amp_pool, nonamp_pool)
    membership = build_membership(
        amp_pool, sampled_pool_indices, retained_sample_orders, degrees
    )
    observed_counts = membership["group"].value_counts().to_dict()
    for group in GROUPS:
        _require_equal(
            observed_counts.get(group, 0), EXPECTED_COUNTS[group], f"{group} count"
        )
    _require_equal(
        int(membership["sampled"].sum()),
        EXPECTED_COUNTS["sampled"],
        "Sampled flag count",
    )
    retained_degrees = membership.loc[
        membership["common_retained"], "full_candidate_degree"
    ]
    if retained_degrees.le(0).any():
        raise ValueError(
            "A common retained positive has no static full-window candidate"
        )

    summary, contrasts = summarize_groups(membership)
    support = candidate_support_summary(membership)
    support_counts = {
        row.group: {
            "zero_candidates": int(row.zero_candidates),
            "one_or_more_candidates": int(row.one_or_more_candidates),
        }
        for row in support.itertuples(index=False)
    }
    return {
        "membership": membership,
        "group_summary": summary,
        "candidate_support_summary": support,
        "standardized_differences": contrasts,
        "latex": latex_table(summary, contrasts, support),
        "observed_counts": {group: int(observed_counts[group]) for group in GROUPS},
        "support_counts": support_counts,
        "builder_metadata": metadata,
    }


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    handle = io.StringIO(newline="")
    frame.to_csv(handle, index=False, lineterminator="\n", float_format="%.17g")
    return handle.getvalue().encode("utf-8")


def immutable_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(
                f"Existing audit artifact differs; refusing overwrite: {path}"
            )
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def _safe_declared_path(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"Declared audit artifact escapes root: {relative}") from error
    return candidate


def verify_declared_outputs(root: Path, declared: dict[str, str]) -> None:
    for relative, expected_hash in declared.items():
        path = _safe_declared_path(root, relative)
        if not path.is_file() or sha256(path) != expected_hash:
            raise ValueError(f"Audit artifact missing or changed: {relative}")


def _manifest(root: Path, audit: AuditResult, output_hashes: dict[str, str]) -> dict:
    return {
        "schema_version": 1,
        "analysis_date": "2026-10-11",
        "analysis": "APD3 positive matchability and evaluated-subset audit",
        "audit_code_sha256": sha256(Path(__file__)),
        "source_sha256": EXPECTED_SOURCE_SHA256,
        "frozen_procedure_output_sha256": EXPECTED_FROZEN_OUTPUT_SHA256,
        "settings": {
            "seed": SEED,
            "maximum_sampled_positives": MAX_PAIRS,
            "matching_windows": reproducibility.MATCH_WINDOWS,
            "sampling": "numpy.default_rng(seed).permutation(APD3 pool)[:3000]",
            "retained_definition": "intersection of AMP indices retained by all four frozen benchmark pair tables",
            "candidate_degree_definition": "number of curated UniProt non-AMPs within length +/-2, net charge +/-0.5, and mean hydrophobicity +/-0.1 before without-replacement allocation",
            "standardized_mean_difference_definition": "(mean group A - mean group B) / sqrt((variance group A + variance group B) / 2), with sample variances",
        },
        "expected_counts": EXPECTED_COUNTS,
        "observed_counts": {
            "apd3_pool": int(audit["builder_metadata"]["amp_pool_available"]),
            "nonamp_pool": int(audit["builder_metadata"]["nonamp_pool_available"]),
            "sampled": EXPECTED_COUNTS["sampled"],
            **audit["observed_counts"],
        },
        "candidate_support_counts": audit["support_counts"],
        "output_sha256": output_hashes,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "interpretation_limits": [
            "The audit is descriptive and does not identify a causal effect of matching.",
            "The retained subset is not asserted to represent the APD3 population or deployed discovery candidates.",
            "Candidate degree records caliper eligibility before allocation; it is not an activity or quality score.",
            "The 127 positives outside the draw were excluded by seeded sampling, not by matchability.",
        ],
        "publication_readiness_claimed": False,
    }


def _receipt(manifest_path: Path) -> dict:
    return {
        "schema_version": 1,
        "status": "verified",
        "manifest_sha256": sha256(manifest_path),
        "source_hashes_verified": True,
        "frozen_pair_tables_verified": True,
        "reconstructed_pair_table_values_verified": True,
        "expected_counts_verified": True,
        "statistical_outputs_recomputed": True,
        "declared_output_hashes_verified": True,
        "output_inventory_verified": True,
        "publication_readiness_claimed": False,
    }


def _assert_csv_matches(path: Path, expected: pd.DataFrame) -> None:
    observed = pd.read_csv(path)
    try:
        pd.testing.assert_frame_equal(
            observed,
            expected,
            check_dtype=False,
            check_exact=False,
            rtol=1e-14,
            atol=1e-14,
        )
    except AssertionError as error:
        raise ValueError(
            f"Audit CSV does not match deterministic same-code recomputation: {path}"
        ) from error


def _verify_inventory(root: Path, declared: dict[str, str]) -> None:
    output_dir = root / OUTPUT
    generated_dir = root / GENERATED
    observed = {
        path.relative_to(root).as_posix()
        for directory in (output_dir, generated_dir)
        for path in directory.rglob("*")
        if path.is_file()
    }
    expected = set(declared) | {
        (OUTPUT / "manifest.json").as_posix(),
        (OUTPUT / "verification.json").as_posix(),
    }
    _require_equal(observed, expected, "Audit output inventory")


def build(root: Path) -> dict:
    root = root.resolve()
    audit = reconstruct(root)
    frames = {
        OUTPUT / "apd3_matchability_membership.csv": audit["membership"],
        OUTPUT / "group_summary.csv": audit["group_summary"],
        OUTPUT / "candidate_support_summary.csv": audit["candidate_support_summary"],
        OUTPUT / "standardized_differences.csv": audit["standardized_differences"],
    }
    for relative, frame in frames.items():
        immutable_bytes(root / relative, _csv_bytes(frame))
    table_path = root / GENERATED / "matchability_audit.tex"
    immutable_bytes(table_path, audit["latex"].encode("ascii"))
    declared_paths = [*frames, GENERATED / "matchability_audit.tex"]
    output_hashes = {
        relative.as_posix(): sha256(root / relative) for relative in declared_paths
    }
    manifest_path = root / OUTPUT / "manifest.json"
    immutable_bytes(manifest_path, _json_bytes(_manifest(root, audit, output_hashes)))
    immutable_bytes(
        root / OUTPUT / "verification.json", _json_bytes(_receipt(manifest_path))
    )
    return verify(root)


def verify(root: Path) -> dict:
    root = root.resolve()
    manifest_path = root / OUTPUT / "manifest.json"
    receipt_path = root / OUTPUT / "verification.json"
    if not manifest_path.is_file() or not receipt_path.is_file():
        raise ValueError(
            "Matchability audit manifest or verification receipt is missing"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    _require_equal(
        manifest["audit_code_sha256"], sha256(Path(__file__)), "Audit code hash"
    )
    _require_equal(
        manifest["source_sha256"], EXPECTED_SOURCE_SHA256, "Declared source hashes"
    )
    _require_equal(
        manifest["frozen_procedure_output_sha256"],
        EXPECTED_FROZEN_OUTPUT_SHA256,
        "Declared frozen output hashes",
    )
    verify_expected_hashes(
        root, EXPECTED_SOURCE_SHA256, "Source or procedure dependency"
    )
    verify_expected_hashes(
        root, EXPECTED_FROZEN_OUTPUT_SHA256, "Frozen procedure output"
    )
    verify_declared_outputs(root, manifest["output_sha256"])
    _verify_inventory(root, manifest["output_sha256"])
    _require_equal(receipt, _receipt(manifest_path), "Verification receipt")

    audit = reconstruct(root)
    _assert_csv_matches(
        root / OUTPUT / "apd3_matchability_membership.csv", audit["membership"]
    )
    _assert_csv_matches(root / OUTPUT / "group_summary.csv", audit["group_summary"])
    _assert_csv_matches(
        root / OUTPUT / "candidate_support_summary.csv",
        audit["candidate_support_summary"],
    )
    _assert_csv_matches(
        root / OUTPUT / "standardized_differences.csv",
        audit["standardized_differences"],
    )
    _require_equal(
        (root / GENERATED / "matchability_audit.tex").read_text(encoding="ascii"),
        audit["latex"],
        "Generated LaTeX table",
    )
    recomputed_manifest = _manifest(root, audit, manifest["output_sha256"])
    _require_equal(manifest, recomputed_manifest, "Audit manifest")
    return {
        **receipt,
        "counts": manifest["observed_counts"],
        "candidate_support_counts": manifest["candidate_support_counts"],
        "output_files": len(manifest["output_sha256"]) + 2,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    operation = build if args.command == "build" else verify
    print(json.dumps(operation(args.root), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
