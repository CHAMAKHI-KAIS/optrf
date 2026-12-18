from itertools import product

import numpy as np
import pytest

from rfopt.components import load_components
from rfopt.core import evaluate_receiver, power_ceiling
from rfopt.ga import (
    STAGE_ORDER, build_candidates, gene_sizes, search_space_size,
    is_valid, random_chromosome, decode, evaluate_chromosome,
    tournament_select, select_parent,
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


# ---------------------------------------------------------------
# Tournament selection
# ---------------------------------------------------------------


def test_tournament_full_size_always_picks_best():
    scores = [5.0, 1.0, 3.0, 4.0]
    rng = np.random.default_rng(0)
    for _ in range(100):
        assert tournament_select(scores, k=4, rng=rng) == 1


def test_tournament_worst_never_wins_when_k_ge_2():
    # Without replacement, the worst individual always meets a better one.
    scores = [5.0, 1.0, 3.0, 4.0]
    rng = np.random.default_rng(1)
    winners = {tournament_select(scores, k=2, rng=rng) for _ in range(2000)}
    assert 0 not in winners


def test_tournament_k2_win_probabilities():
    # n = 4, k = 2: P(rank r wins) = C(n-r, k-1) / C(n, k)
    #   best: 3/6, 2nd: 2/6, 3rd: 1/6, worst: 0
    scores = [5.0, 1.0, 3.0, 4.0]          # best = idx 1, then 2, 3, 0
    rng = np.random.default_rng(2)
    trials = 12000
    counts = np.zeros(4)
    for _ in range(trials):
        counts[tournament_select(scores, k=2, rng=rng)] += 1
    freq = counts / trials
    assert freq[1] == pytest.approx(3 / 6, abs=0.02)
    assert freq[2] == pytest.approx(2 / 6, abs=0.02)
    assert freq[3] == pytest.approx(1 / 6, abs=0.02)
    assert freq[0] == 0.0


def test_tournament_reproducible():
    scores = [5.0, 1.0, 3.0, 4.0, 2.0, 6.0]
    r1, r2 = np.random.default_rng(7), np.random.default_rng(7)
    a = [tournament_select(scores, 2, r1) for _ in range(20)]
    b = [tournament_select(scores, 2, r2) for _ in range(20)]
    assert a == b


def test_tournament_invalid_k():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        tournament_select([1.0, 2.0], k=0, rng=rng)
    with pytest.raises(ValueError):
        tournament_select([1.0, 2.0], k=3, rng=rng)


def test_select_parent_returns_copy():
    population = [[0, 0, 0, 0, 0], [1, 1, 0, 0, 1]]
    scores = [900.0, 486.0]
    parent = select_parent(population, scores, k=2,
                           rng=np.random.default_rng(0))
    assert parent == [1, 1, 0, 0, 1]
    parent[0] = 99
    assert population[1] == [1, 1, 0, 0, 1]   # original untouched
