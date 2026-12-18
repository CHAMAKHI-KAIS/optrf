
from rfopt.standards import derive_spec


def test_default_wcdma_spec():
    spec, assumptions = derive_spec()

    assert spec.name == "WCDMA-B1"
    assert spec.NF_max > 0
    assert spec.IIP3_min == -15.5
    assert assumptions["bandwidth_hz"] == 3.84e6


def test_bandwidth_changes_nf():
    spec_384, _ = derive_spec(bandwidth_hz=3.84e6)
    spec_10, _ = derive_spec(bandwidth_hz=10e6)

    assert spec_10.NF_max < spec_384.NF_max


def test_margins_make_constraints_stricter():
    spec, _ = derive_spec(nf_margin=2, ip3_margin=2)
    stricter, _ = derive_spec(nf_margin=3, ip3_margin=3)

    assert stricter.NF_max < spec.NF_max
    assert stricter.IIP3_min > spec.IIP3_min
