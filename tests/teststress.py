import pytest

from rfopt.standards import derive_spec, stress_spec


def test_stress_spec_values():
    s = stress_spec("SYN-STRESS-1")
    assert s.NF_max == 5.0
    assert s.IIP3_min == 0.0
    assert s.G_target == 25.0
    assert s.G_tol == 1.0


def test_stress_spec_is_labelled_experimental():
    assert "not 3GPP" in stress_spec().name


def test_stress_is_stricter_than_derived():
    derived, _ = derive_spec()
    s = stress_spec()
    assert s.NF_max < derived.NF_max
    assert s.IIP3_min > derived.IIP3_min


def test_stress_returns_independent_copies():
    a = stress_spec()
    a.NF_max = 99.0
    assert stress_spec().NF_max == 5.0


def test_unknown_scenario_raises():
    with pytest.raises(ValueError):
        stress_spec("does-not-exist")
