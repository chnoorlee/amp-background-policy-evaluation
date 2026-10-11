"""Behavioral invariants of incidence-preserving randomization."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from bib_reuse_control import remap_incidence


def test_remapping_preserves_all_reuse_but_changes_identities():
    draws = [["A", "B", "C"], ["B", "C", "D"], ["A", "C", "E"]]
    pool = list("ABCDEFGHIJKL")
    actual, mapping = remap_incidence(draws, pool, 21011)
    assert actual == remap_incidence(draws, pool, 21011)[0]
    assert actual != draws
    assert len(set(mapping.values())) == 5
    assert sorted(Counter(s for d in actual for s in d).values()) == [1, 1, 2, 2, 3]
    for i, j in combinations(range(3), 2):
        assert len(set(actual[i]) & set(actual[j])) == len(set(draws[i]) & set(draws[j]))


@pytest.mark.parametrize("draws,pool", [([["A", "A"]], ["A", "B"]), ([["A"]], ["A", "A"]), ([["Z"]], ["A", "B"])])
def test_invalid_identity_inputs_fail(draws, pool):
    with pytest.raises(ValueError):
        remap_incidence(draws, pool, 42)
