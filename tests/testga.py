from itertools import product

import numpy as np
import pytest

from rfopt.components import load_components
from rfopt.core import evaluate_receiver, power_ceiling
from rfopt.ga import (
    STAGE_ORDER, build_candidates, gene_sizes, search_space_size,
    is_valid, random_chromosome, decode, evaluate_chromosome,
)
from rfopt.standards import derive_spec


@pytest.fixture
def real_candidates():
    df = load_components("data/components.csv")
    return build_candidates(df, exclude_parts=["MAX2641"])


def test_gene_sizes_real(real_candidates):
    # RF filter 2, LNA 2 (MAX2641 excluded), mixer 1, IF filter 1, IF amp 2
    assert gene_sizes(real_candidates) == [2, 2, 1, 1, 2]
    assert search_space_size(real_candidates) == 8


def test_exclusion_removes_part(real_candidates):
    parts = [c["part"] for c in real_candidates["LNA"]]
    assert "MAX2641" not in parts


def test_validity(real_candidates):
    assert is_valid([0, 1, 0, 0, 1], real_candidates)
    assert not is_valid([0, 2, 0, 0, 1], real_candidates)   # out of range
    assert not is_valid([0, -1, 0, 0, 1], real_candidates)  # negative
    assert not is_valid([0, 1, 0, 0], real_candidates)      # missing stage
    assert not is_valid([0, 1.0, 0, 0, 1], real_candidates) # not an integer


def test_decode_order(real_candidates):
    chain = decode([0, 0, 0, 0, 0], real_candidates)
    assert [s["stage"] for s in chain] == STAGE_ORDER


def test_decode_invalid_raises(real_candidates):
    with pytest.raises(ValueError):
        decode([0, 5, 0, 0, 0], real_candidates)


def test_random_chromosome_valid_and_reproducible(real_candidates):
    a = random_chromosome(real_candidates, np.random.default_rng(42))
    b = random_chromosome(real_candidates, np.random.default_rng(42))
    assert a == b

    rng = np.random.default_rng(0)
    for _ in range(200):
        assert is_valid(random_chromosome(real_candidates, rng),
                        real_candidates)


def test_all_chromosomes_match_brute_force(real_candidates):
    """The 8 chromosomes reproduce the Phase 1 exhaustive search."""
    spec, _ = derive_spec()
    ceiling = power_ceiling(real_candidates)

    sizes = gene_sizes(real_candidates)
    chromosomes = [list(c) for c in product(*(range(n) for n in sizes))]
    assert len(chromosomes) == 8

    scores = []
    for chrom in chromosomes:
        r = evaluate_chromosome(chrom, real_candidates, spec, ceiling)
        direct = evaluate_receiver(decode(chrom, real_candidates), spec)
        assert r["NF_dB"] == pytest.approx(direct["NF_dB"])
        assert r["feasible"] == direct["feasible"]
        scores.append(r["objective"])

    assert sum(s < ceiling for s in scores) == 3   # 3 feasible chains
    assert min(scores) == pytest.approx(486.0)     # best = 486 mW

    best = decode(chromosomes[int(np.argmin(scores))], real_candidates)
    assert [c["part"] for c in best] == [
        "BFCG-162W+", "HMC618A", "HMC213B", "HD34358", "CMA-63+"
    ]
    assert best[1]["config"] == "Vdd3V_Rb10k"
