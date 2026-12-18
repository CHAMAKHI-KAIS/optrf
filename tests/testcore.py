from rfopt.core import total_dc_power, total_gain, cascade_nf, cascade_iip3,total_dc_power, filter_attenuation, evaluate_receiver
from rfopt.components import load_components, select_chain
from rfopt.standards import Spec   

def test_total_gain():
    stages = [
        {"gain_dB": -2, "NF_dB": 2},
        {"gain_dB": 15, "NF_dB": 1},
    ]

    assert total_gain(stages) == 13


def test_single_stage_nf():
    stages = [
        {"gain_dB": 15, "NF_dB": 2},
    ]

    assert abs(cascade_nf(stages) - 2) < 1e-9

def test_two_stage_nf():
    stages = [
        {"gain_dB": -2, "NF_dB": 2},
        {"gain_dB": 15, "NF_dB": 1},
    ]

    result = cascade_nf(stages)

    assert abs(result - 3.0) < 0.02

def test_two_stage_iip3():
    stages = [
        {"gain_dB": 10, "NF_dB": 2, "IIP3_dBm": 20},
        {"gain_dB": 10, "NF_dB": 3, "IIP3_dBm": 20},
    ]

    result = cascade_iip3(stages)

    assert abs(result - 9.586) < 0.02

#test components selection


def test_select_chain():
    df = load_components("data/components.csv")

    selections = {
    "RF_filter": {"part": "AM2140B205"},
    "LNA": {"part": "HMC618A", "config": "Vdd5V_Rb470"},
    "mixer": {"part": "HMC213B", "config": "LO13dBm"},
    "IF_filter": {"part": "HD34358"},
    "IF_amp": {"part": "CMA-63+"},
    }
    chain = select_chain(df, selections)

    assert len(chain) == 5
    assert [s["stage"] for s in chain] == [
        "RF_filter", "LNA", "mixer", "IF_filter", "IF_amp"
    ]
def test_total_dc_power():
    stages = [
        {"power_mW": 0, "power_type": "none"},
        {"power_mW": 445, "power_type": "dc"},
        {"power_mW": 20, "power_type": "lo_drive"},
        {"power_mW": 345, "power_type": "dc"},
    ]

    assert total_dc_power(stages) == 790



def test_filter_attenuation():
    rf_filter = {
        "stage": "RF_filter",
        "rej_image_dB": 30,
        "rej_10MHz_dB": 20,
        "rej_20MHz_dB": 35,
    }

    lna = {
        "stage": "LNA",
    }

    unknown_filter = {
        "stage": "IF_filter",
        "rej_10MHz_dB": None,
    }

    assert filter_attenuation(rf_filter, "image") == 30
    assert filter_attenuation(lna, "image") == 0.0
    assert filter_attenuation(unknown_filter, "10MHz") is None


def test_evaluate_receiver():
    stages = [
        {"gain_dB": 5, "NF_dB": 2, "IIP3_dBm": 20,
         "power_mW": 0, "power_type": "none"},
        {"gain_dB": 20, "NF_dB": 2, "IIP3_dBm": 20,
         "power_mW": 100, "power_type": "dc"},
    ]

    spec = Spec(
        name="TEST",
        NF_max=5,
        IIP3_min=0,
        G_target=25,
        G_tol=1,
    )

    result = evaluate_receiver(stages, spec)

    assert result["gain_ok"]
    assert result["NF_ok"]
    assert result["IIP3_ok"]
    assert result["feasible"]
    assert result["power_mW"] == 100

#bech yrufez l5aybin 
def test_infeasible_receiver():
    stages = [
        {"gain_dB": 5, "NF_dB": 8, "IIP3_dBm": -5,
         "power_mW": 0, "power_type": "none"},
        {"gain_dB": 10, "NF_dB": 6, "IIP3_dBm": 0,
         "power_mW": 100, "power_type": "dc"},
    ]

    spec = Spec(
        name="TEST",
        NF_max=5,
        IIP3_min=10,
        G_target=25,
        G_tol=1,
    )

    result = evaluate_receiver(stages, spec)

    assert not result["feasible"]
    assert not result["gain_ok"]
    assert not result["NF_ok"]
    assert not result["IIP3_ok"]