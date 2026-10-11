import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import public_metric_replay as replay


def test_censored_threshold_boundaries_preserve_unknowns():
    assert replay.native_labels([32, 32, 64], ["=", ">", "="], 32).tolist() == [1, 0, 0]
    assert replay.native_labels([128], [">"], 32).tolist() == [0]
    for values, relations in [([16], [">"]), ([32], [">="]), ([np.nan], ["="]), ([32], [""])]:
        with pytest.raises(ValueError):
            replay.native_labels(values, relations, 32)


def test_paired_estimand_is_mean_of_ten_differences_not_ensemble():
    rng = np.random.default_rng(19)
    labels = np.array([1, 0, 1, 0, 1, 0])
    original, matched = rng.random((10, 6)), rng.random((10, 6))
    rows = []
    for seed, u, m in zip(replay.SEEDS, original, matched):
        for policy, scores in [("original_unmatched", u), ("fully_matched", m)]:
            ap = average_precision_score(labels, scores)
            rows.append(dict(study_id="synthetic", species="species", strain="strain", threshold=32,
                             filter="sequence70_disjoint", design_phase="all_published", model="ESM_LR",
                             policy=policy, replicate_seed=seed, AP=ap, AUROC=ap))
    result = replay.paired_contrasts(pd.DataFrame(rows)).query("metric == 'AP'").iloc[0]["mean"]
    expected = np.mean([average_precision_score(labels, m) - average_precision_score(labels, u) for u, m in zip(original, matched)])
    ensemble = average_precision_score(labels, matched.mean(0)) - average_precision_score(labels, original.mean(0))
    assert result == pytest.approx(expected)
    assert abs(result - ensemble) > 0.01
    with pytest.raises(ValueError, match="all ten"):
        replay.paired_contrasts(pd.DataFrame(rows).query("replicate_seed != 1042"))


def test_result_comparison_rejects_missing_or_undefined_rows():
    expected = pd.DataFrame({"key": [1, 2], "AP": [0.4, np.nan]})
    assert replay.compare_frames(expected, expected.copy(), ["key"], ["AP"]) == 0
    with pytest.raises(ValueError, match="inventories differ"):
        replay.compare_frames(expected.iloc[:1], expected, ["key"], ["AP"])
    with pytest.raises(ValueError, match="Undefined"):
        replay.compare_frames(expected.fillna(0), expected, ["key"], ["AP"])


def test_public_inventory_rejects_changed_bytes_and_path_escape(tmp_path):
    (tmp_path / "metadata").mkdir()
    data = tmp_path / "measurements.csv"
    data.write_bytes(b"value\n32\n")
    item = {"path": data.name, "bytes": data.stat().st_size, "sha256": hashlib.sha256(data.read_bytes()).hexdigest()}
    manifest = tmp_path / "metadata/public_inventory.json"
    manifest.write_text(json.dumps({"files": [item]}))
    assert replay.verify_inventory(tmp_path) == 1
    data.write_bytes(b"value\n64\n")
    with pytest.raises(ValueError, match="changed"):
        replay.verify_inventory(tmp_path)
    item["path"] = "../outside.csv"
    manifest.write_text(json.dumps({"files": [item]}))
    with pytest.raises(ValueError, match="Unsafe"):
        replay.verify_inventory(tmp_path)


def test_predictions_require_all_models_and_each_identity():
    rows = [dict(identity=identity, replicate_seed=seed, policy=policy, model=model, probability=0.5)
            for identity in ["a", "b"] for seed in replay.SEEDS for policy in replay.POLICIES for model in replay.MODELS]
    predictions = pd.DataFrame(rows)
    replay.validate_predictions(predictions, {"a", "b"})
    with pytest.raises(ValueError, match="Missing or unexpected"):
        replay.validate_predictions(predictions.iloc[:-1], {"a", "b"})
    with pytest.raises(ValueError, match="Incomplete"):
        replay.validate_predictions(predictions.query("replicate_seed != 1042"), {"a", "b"})
    with pytest.raises(ValueError, match="Duplicate"):
        replay.validate_predictions(pd.concat([predictions, predictions.iloc[:1]]), {"a", "b"})


def test_unavailable_outcome_never_inherits_a_label_from_an_active_cohort():
    measurements = pd.DataFrame({"measurement_id": ["known", "missing", "mass_unit"],
                                 "sequence_sha256": ["same", "same", "different"],
                                 "mic_value": [32, np.nan, 8], "mic_relation": ["=", "", "="],
                                 "mic_unit": ["uM", "uM", "ug/mL"], "eligible": [True, False, False]})
    cohorts = pd.DataFrame({"sequence_sha256": ["same"], "sequence_id": ["x01"],
                           "component70": [4], "sequence70_disjoint": [True]})
    result = replay.micromolar_members(measurements, cohorts)
    assert result.loc[0, "label"] == 1
    assert result.label.isna().tolist() == [False, True, True]
    assert result.included.tolist() == [True, False, False]
    measurements.loc[2, "eligible"] = True
    with pytest.raises(ValueError, match="native micromolar"):
        replay.micromolar_members(measurements, cohorts)


def test_public_ranking_ties_use_frozen_ids_and_empty_is_undefined():
    assert replay.rank_precision(np.array([1, 0]), np.array([0.7, 0.7]), np.array(["x02", "x01"]), 1) == 0
    assert replay.rank_precision(np.array([1, 0]), np.array([0.7, 0.7]), np.array(["x02", "x01"]), 20) == 0.5
    assert np.isnan(replay.rank_precision(np.array([]), np.array([]), np.array([]), 10))


def test_public_component_deletion_removes_all_related_members():
    labels = np.array([1, 1, 0, 0])
    unmatched = np.tile([0.1, 0.2, 0.8, 0.9], (10, 1))
    matched = np.tile([0.9, 0.8, 0.2, 0.1], (10, 1))
    rows = replay.public_component_deletions(labels, unmatched, matched, ["a", "b", "c", "d"], [7, 7, 9, 10])
    deleted = next(r for r in rows if r["metric"] == "AP" and r["omitted_component70"] == 7)
    assert deleted["n_removed"] == deleted["n_removed_positive"] == 2
    assert deleted["n_remaining"] == 2
    assert deleted["n_remaining_components"] == 2
    assert np.isnan(deleted["deleted_mean"])
    assert deleted["n_defined_pairs"] == 0
    precision = next(r for r in rows if r["metric"] == "P@10" and r["omitted_component70"] == 7)
    assert precision["deleted_mean"] == 0
    assert precision["is_exhaustive"] is True
    assert precision["ranking_comparison_informative"] is False


def test_reuse_scores_require_every_condition_seed_and_identity():
    rows = [dict(sequence_sha256=identity, condition=condition, replicate_seed=seed, probability=0.5)
            for identity in ["a", "b"] for condition in replay.REUSE_CONDITIONS for seed in replay.SEEDS]
    predictions = pd.DataFrame(rows)
    replay.validate_reuse_predictions(predictions, {"a", "b"})
    with pytest.raises(ValueError, match="fifty"):
        replay.validate_reuse_predictions(predictions.query("condition != 'reuse_random_21013'"), {"a", "b"})
    with pytest.raises(ValueError, match="identity"):
        replay.validate_reuse_predictions(predictions.iloc[:-1], {"a", "b"})
    predictions.loc[0, "probability"] = np.inf
    with pytest.raises(ValueError, match="probability"):
        replay.validate_reuse_predictions(predictions, {"a", "b"})
