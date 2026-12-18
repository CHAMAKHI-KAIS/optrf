import pytest

from rfopt.core import constraint_violation, objective, power_ceiling
from rfopt.standards import Spec

SPEC = Spec(name="test", NF_max=9.0, IIP3_min=-15.0, G_target=25.0, G_tol=1.0)


def make_results(gain, nf, iip3, power):
    return {"gain_dB": gain, "NF_dB": nf, "IIP3_dBm": iip3, "power_mW": power}


def test_feasible_has_zero_violation():
    r = make_results(24.4, 4.8, 4.6, 486.0)
    assert constraint_violation(r, SPEC)["total"] == 0.0


def test_gain_on_boundary_is_feasible():
    r = make_results(26.0, 4.8, 4.6, 486.0)
    assert constraint_violation(r, SPEC)["total"] == 0.0


def test_gain_too_low():
    # |23.6 - 25| - 1 = 0.4 dB
    r = make_results(23.6, 4.8, 4.6, 486.0)
    v = constraint_violation(r, SPEC)
    assert v["gain"] == pytest.approx(0.4)
    assert v["NF"] == 0.0
    assert v["IIP3"] == 0.0


def test_all_three_violated():
    # gain: |27.5-25|-1 = 1.5 ; NF: 10-9 = 1.0 ; IIP3: -15-(-17) = 2.0
    r = make_results(27.5, 10.0, -17.0, 300.0)
    v = constraint_violation(r, SPEC)
    assert v["gain"] == pytest.approx(1.5)
    assert v["NF"] == pytest.approx(1.0)
    assert v["IIP3"] == pytest.approx(2.0)
    assert v["total"] == pytest.approx(4.5)


def test_objective_feasible_is_power():
    r = make_results(24.4, 4.8, 4.6, 486.0)
    assert objective(r, SPEC, p_ceiling_mW=1000.0) == 486.0


def test_objective_infeasible_value():
    # 1000 + 100 * 4.5 = 1450
    r = make_results(27.5, 10.0, -17.0, 300.0)
    assert objective(r, SPEC, p_ceiling_mW=1000.0) == pytest.approx(1450.0)


def test_feasible_always_beats_infeasible():
    # Infeasible chain: low power, tiny violation (0.01 dB), very small w.
    bad = make_results(23.99, 4.8, 4.6, 10.0)
    good = make_results(25.0, 4.8, 4.6, 999.0)
    f_bad = objective(bad, SPEC, p_ceiling_mW=1000.0, w_mW_per_dB=1.0)
    f_good = objective(good, SPEC, p_ceiling_mW=1000.0, w_mW_per_dB=1.0)
    assert f_good < f_bad


def test_invalid_parameters():
    r = make_results(24.4, 4.8, 4.6, 486.0)
    with pytest.raises(ValueError):
        objective(r, SPEC, p_ceiling_mW=1000.0, w_mW_per_dB=0.0)
    with pytest.raises(ValueError):
        objective(r, SPEC, p_ceiling_mW=0.0)


def test_power_ceiling_hand_example():
    # Per-stage max DC: 0 (passive) + 445 + 0 (LO drive excluded) + 410 = 855
    candidates = {
        "RF_filter": [{"power_mW": 0.0, "power_type": "none"}],
        "LNA": [
            {"power_mW": 445.0, "power_type": "dc"},
            {"power_mW": 141.0, "power_type": "dc"},
        ],
        "mixer": [{"power_mW": 20.0, "power_type": "lo_drive"}],
        "IF_amp": [
            {"power_mW": 345.0, "power_type": "dc"},
            {"power_mW": 410.0, "power_type": "dc"},
        ],
    }
    assert power_ceiling(candidates) == pytest.approx(855.0)


def test_power_ceiling_empty_stage_raises():
    with pytest.raises(ValueError):
        power_ceiling({"LNA": []})
