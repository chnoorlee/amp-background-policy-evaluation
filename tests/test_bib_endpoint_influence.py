"""Behavioral guards against changing estimands or missing-outcome meaning."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import bib_endpoint_influence as influence


def fixture():
    rng = np.random.default_rng(19)
    return (np.array([1, 0, 1, 0, 1, 0]), rng.random((10, 6)), rng.random((10, 6)),
            np.array(list("abcdef")), np.array([1, 1, 2, 3, 4, 5]))


def test_mean_paired_ap_is_not_ap_of_ensemble_probabilities():
    y, u, m, ids, components = fixture()
    summary, rows, pairs = influence.component_diagnostics(y, u, m, ids, components)
    expected = np.mean([average_precision_score(y, mm) - average_precision_score(y, uu) for uu, mm in zip(u, m)])
    ensemble = average_precision_score(y, m.mean(axis=0)) - average_precision_score(y, u.mean(axis=0))
    assert summary["full_mean"] == pytest.approx(expected)
    assert abs(expected - ensemble) > 0.01
    assert len(rows) == 5 and len(pairs) == 50
    assert {r["replicate_seed"] for r in pairs} == set(range(1042, 1052))


def test_all_members_of_frozen_component_are_removed_together():
    y, u, m, ids, components = fixture()
    _, rows, pairs = influence.component_diagnostics(y, u, m, ids, components)
    removed = next(r for r in rows if r["omitted_component70"] == 1)
    assert removed["n_removed"] == 2
    assert removed["n_removed_positive"] == removed["n_removed_negative"] == 1
    assert removed["n_remaining_components"] == 4
    expected = np.mean([average_precision_score(y[2:], mm[2:]) - average_precision_score(y[2:], uu[2:]) for uu, mm in zip(u, m)])
    assert removed["deleted_mean"] == pytest.approx(expected)
    assert removed["deleted_mean"] == pytest.approx(np.mean([p["contrast"] for p in pairs if p["omitted_component70"] == 1]))


def test_one_class_deletion_is_undefined_for_ap_but_not_precision():
    y = np.array([1, 1, 0])
    u = np.tile([0.9, 0.3, 0.6], (10, 1))
    m = np.tile([0.9, 0.6, 0.3], (10, 1))
    summary, rows, _ = influence.component_diagnostics(y, u, m, np.array(list("abc")), np.array([1, 1, 2]))
    assert summary["n_undefined_deletions"] == 2
    assert np.isnan(summary["minimum_deleted_mean"])
    assert {r["undefined_reason"] for r in rows} == {"one_class_endpoint"}
    effects, reason, exhaustive = influence.paired_effect(y[:2], u[:, :2], m[:, :2], np.array(list("ab")), "P@10")
    assert reason == "" and exhaustive and np.all(effects == 0)


def test_empty_endpoint_retained_without_fake_zero_effect():
    summary, rows, _ = influence.component_diagnostics(np.array([], int), np.empty((10, 0)), np.empty((10, 0)), np.array([]), np.array([]))
    assert summary["undefined_reason"] == "empty_endpoint"
    assert np.isnan(summary["full_mean"]) and rows == []


def test_precision_at_exact_budget_is_exhaustive_and_not_informative():
    y = np.array([1, 0] * 6)
    u = np.tile(np.arange(12), (10, 1))
    m = -u
    ids = np.array([f"s{i:02}" for i in range(12)])
    components = np.repeat(np.arange(6), 2)
    summary, rows, _ = influence.component_diagnostics(y, u, m, ids, components, "P@10")
    assert not summary["full_is_exhaustive"]
    assert summary["n_exhaustive_deletions"] == 6
    assert summary["n_informative_deletions"] == 0
    assert all(r["deleted_mean"] == 0 and r["is_exhaustive"] for r in rows)


def test_precision_ties_use_ids_and_do_not_depend_on_row_order():
    y = np.array([1] * 10 + [0])
    ids = np.array([f"s{i:02}" for i in range(11)])
    u = np.zeros((10, 11))
    m = np.tile(np.arange(11), (10, 1))
    expected, _, _ = influence.paired_effect(y, u, m, ids, "P@10")
    order = np.arange(11)[::-1]
    actual, _, _ = influence.paired_effect(y[order], u[:, order], m[:, order], ids[order], "P@10")
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(expected, -0.1)


@pytest.mark.parametrize("bad", ["yes", "False ", "", np.nan])
def test_boolean_membership_rejects_unknown_values(bad):
    with pytest.raises(ValueError):
        influence.boolean(pd.Series([True, bad]))


def test_missing_pair_and_nonfinite_score_fail():
    y, u, m, ids, _ = fixture()
    with pytest.raises(ValueError):
        influence.paired_effect(y, u[:9], m, ids, "AP")
    m[0, 0] = np.nan
    with pytest.raises(ValueError):
        influence.paired_effect(y, u, m, ids, "AP")


def test_na_outcome_is_unknown_and_never_inactive_or_untested():
    common = dict(study_id="apex_2024", assay_id="assay", species="Escherichia coli", strain="strain",
                  peptide_id="candidate", sequence="AAAA", mic_unit="uM")
    measurements = pd.DataFrame([
        {**common, "measurement_id": "known", "mic_value": "64", "mic_relation": ">", "eligible": True, "exclusion_reason": ""},
        {**common, "measurement_id": "unknown", "mic_value": "", "mic_relation": "", "eligible": False,
         "exclusion_reason": "unresolved_non_numeric_mic;NA_not_unambiguously_defined_no_censoring_inferred"},
    ])
    members = pd.DataFrame([
        dict(measurement_id="known", included=True, label=0, component70=1, analysis_exclusion_reason=""),
        dict(measurement_id="unknown", included=False, label=np.nan, component70=np.nan, analysis_exclusion_reason="source_ineligible"),
    ])
    result = influence.availability(measurements, members)
    flow = result["outcome_availability"].iloc[0]
    assert flow.n_reported_numeric_or_censored_cells == 1
    assert flow.n_unresolved_or_absent_reason_unknown == 1
    assert flow.n_negative == 1
    assert np.isnan(flow.n_actually_tested_total)
    row = result["outcome_availability_records"].query("measurement_id == 'unknown'").iloc[0]
    assert row.confirmed_measurement_status == "unknown_not_inferred_untested_or_inactive"
    assert np.isnan(row.label)


def test_skipped_bootstrap_gate_is_not_100_percent_undefined_resamples():
    common = {**dict.fromkeys(influence.KEYS, "fixture"), "metric": "AP", "requested_resamples": 2000,
              "uncertainty_scope": "conditional"}
    source = pd.DataFrame([
        {**common, "valid_resamples": 0, "interval_reason": "fewer_than_five_observed_members_per_class"},
        {**common, "valid_resamples": 1999, "interval_reason": np.nan},
        {**common, "valid_resamples": 0, "interval_reason": "no_valid_two_class_resamples"},
    ])
    result = influence.bootstrap_metadata(source)
    assert result.frozen_AP_bootstrap_attempted_resamples.tolist() == [0, 2000, 2000]
    fractions = result.frozen_AP_bootstrap_undefined_resample_fraction
    assert np.isnan(fractions.iloc[0])
    assert fractions.iloc[1] == pytest.approx(1/2000)
    assert fractions.iloc[2] == 1
