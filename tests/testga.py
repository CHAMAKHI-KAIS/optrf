from itertools import product

import numpy as np
import pytest

from rfopt.components import load_components
from rfopt.core import evaluate_receiver, power_ceiling
from rfopt.ga import (
    STAGE_ORDER, build_candidates, gene_sizes, search_space_size,
    is_valid, random_chromosome, decode, evaluate_chromosome,
    tournament_select, select_parent, uniform_crossover, mutate, run_ga,
)
from rfopt.standards import derive_spec


@pytest.fixture
def real_candidates():
    df = load_components("data/components.csv")
    return build_candidates(df, exclude_parts=["MAX2641"])


@pytest.fixture
def synthetic_candidates():
    df = load_components("data/components_synthetic.csv")
    return build_candidates(df)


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


# ---------------------------------------------------------------
# Uniform crossover
# ---------------------------------------------------------------

A = [0, 1, 2, 3, 4]
B = [5, 6, 7, 8, 9]


def test_crossover_genes_stay_in_position():
    rng = np.random.default_rng(3)
    for _ in range(500):
        c1, c2 = uniform_crossover(A, B, rng, pc=1.0)
        for i in range(5):
            # each position keeps exactly the two parental genes
            assert {c1[i], c2[i]} == {A[i], B[i]}


def test_crossover_pc_zero_returns_copies():
    rng = np.random.default_rng(0)
    c1, c2 = uniform_crossover(A, B, rng, pc=0.0)
    assert c1 == A and c2 == B
    c1[0] = 99
    assert A[0] == 0          # parents are not modified


def test_crossover_identical_parents():
    rng = np.random.default_rng(0)
    c1, c2 = uniform_crossover(A, A, rng, pc=1.0)
    assert c1 == A and c2 == A


def test_crossover_gene_swap_probability():
    # pc = 1: each gene of child 1 comes from B with probability 1/2
    rng = np.random.default_rng(4)
    trials = 4000
    from_b = np.zeros(5)
    for _ in range(trials):
        c1, _ = uniform_crossover(A, B, rng, pc=1.0)
        from_b += [c1[i] == B[i] for i in range(5)]
    assert np.allclose(from_b / trials, 0.5, atol=0.03)


def test_crossover_rate():
    # pc = 0.9: children differ from parents in about 90 % x (1 - 2/32) of
    # cases (with pc applied, 2 of the 32 masks leave the parents unchanged)
    rng = np.random.default_rng(5)
    trials = 6000
    changed = sum(
        uniform_crossover(A, B, rng, pc=0.9)[0] not in (A, B)
        for _ in range(trials)
    )
    assert changed / trials == pytest.approx(0.9 * 30 / 32, abs=0.02)


def test_crossover_reproducible():
    r1, r2 = np.random.default_rng(8), np.random.default_rng(8)
    a = [uniform_crossover(A, B, r1) for _ in range(20)]
    b = [uniform_crossover(A, B, r2) for _ in range(20)]
    assert a == b


def test_crossover_children_valid_real(real_candidates):
    rng = np.random.default_rng(9)
    for _ in range(200):
        pa = random_chromosome(real_candidates, rng)
        pb = random_chromosome(real_candidates, rng)
        c1, c2 = uniform_crossover(pa, pb, rng)
        assert is_valid(c1, real_candidates)
        assert is_valid(c2, real_candidates)


def test_crossover_invalid_inputs():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        uniform_crossover(A, B, rng, pc=1.5)
    with pytest.raises(ValueError):
        uniform_crossover(A, [1, 2], rng)


# ---------------------------------------------------------------
# Random-reset mutation
# ---------------------------------------------------------------

def test_mutation_pm_zero_is_copy(real_candidates):
    chrom = [1, 1, 0, 0, 1]
    child = mutate(chrom, real_candidates, np.random.default_rng(0), pm=0.0)
    assert child == chrom
    assert child is not chrom


def test_mutation_pm_one_real(real_candidates):
    # Sizes [2, 2, 1, 1, 2]: every 2-candidate gene flips to the other
    # candidate; mixer and IF filter (1 candidate) cannot change.
    child = mutate([0, 0, 0, 0, 0], real_candidates,
                   np.random.default_rng(0), pm=1.0)
    assert child == [1, 1, 0, 0, 1]


def test_mutation_never_keeps_value_when_mutated(synthetic_candidates):
    rng = np.random.default_rng(1)
    for _ in range(300):
        chrom = random_chromosome(synthetic_candidates, rng)
        child = mutate(chrom, synthetic_candidates, rng, pm=1.0)
        assert all(c != g for c, g in zip(child, chrom))


def test_mutation_uniform_over_other_values(synthetic_candidates):
    # Size 10, start at 0, pm = 1: each of 1..9 with probability 1/9
    rng = np.random.default_rng(2)
    trials = 9000
    counts = np.zeros(10)
    for _ in range(trials):
        counts[mutate([0] * 5, synthetic_candidates, rng, pm=1.0)[0]] += 1
    assert counts[0] == 0
    assert np.allclose(counts[1:] / trials, 1 / 9, atol=0.015)


def test_mutation_default_rate(synthetic_candidates):
    # Default pm = 1/5: each gene changes with probability 0.2
    rng = np.random.default_rng(3)
    trials = 5000
    changed = np.zeros(5)
    chrom = [3, 3, 3, 3, 3]
    for _ in range(trials):
        child = mutate(chrom, synthetic_candidates, rng)
        changed += [c != g for c, g in zip(child, chrom)]
    assert np.allclose(changed / trials, 0.2, atol=0.02)


def test_mutation_valid_and_input_untouched(real_candidates):
    rng = np.random.default_rng(4)
    for _ in range(200):
        chrom = random_chromosome(real_candidates, rng)
        saved = list(chrom)
        child = mutate(chrom, real_candidates, rng, pm=0.5)
        assert is_valid(child, real_candidates)
        assert chrom == saved


def test_mutation_reproducible(synthetic_candidates):
    r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
    a = [mutate([2, 4, 6, 8, 0], synthetic_candidates, r1) for _ in range(20)]
    b = [mutate([2, 4, 6, 8, 0], synthetic_candidates, r2) for _ in range(20)]
    assert a == b


def test_mutation_invalid_inputs(real_candidates):
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        mutate([0, 0, 0, 0, 0], real_candidates, rng, pm=-0.1)
    with pytest.raises(ValueError):
        mutate([0, 5, 0, 0, 0], real_candidates, rng)


# ---------------------------------------------------------------
# GA loop
# ---------------------------------------------------------------

@pytest.fixture
def real_setup(real_candidates):
    spec, _ = derive_spec()
    return real_candidates, spec, power_ceiling(real_candidates)


def test_ga_finds_real_optimum(real_setup):
    cand, spec, ceiling = real_setup
    result = run_ga(cand, spec, ceiling, pop_size=10, generations=10, seed=0)
    assert result["best_objective"] == pytest.approx(486.0)
    parts = [c["part"] for c in decode(result["best_chromosome"], cand)]
    assert parts[0] == "BFCG-162W+" and parts[4] == "CMA-63+"


def test_ga_best_never_worsens(synthetic_candidates):
    spec = derive_spec()[0]
    ceiling = power_ceiling(synthetic_candidates)
    result = run_ga(synthetic_candidates, spec, ceiling, seed=1)
    best = [h["best_objective"] for h in result["history"]]
    assert all(b2 <= b1 for b1, b2 in zip(best, best[1:]))


def test_ga_evaluation_budget(synthetic_candidates):
    spec = derive_spec()[0]
    ceiling = power_ceiling(synthetic_candidates)
    result = run_ga(synthetic_candidates, spec, ceiling,
                    pop_size=30, generations=40, n_elite=1, seed=2)
    assert result["n_evaluations"] == 30 + 40 * 29      # 1190
    assert len(result["history"]) == 41                 # generations 0..40
    assert result["n_unique"] <= result["n_evaluations"]
    assert 1 <= result["best_found_at_evaluation"] <= result["n_evaluations"]


def test_ga_reported_best_is_consistent(synthetic_candidates):
    spec = derive_spec()[0]
    ceiling = power_ceiling(synthetic_candidates)
    result = run_ga(synthetic_candidates, spec, ceiling, seed=3)
    direct = evaluate_chromosome(result["best_chromosome"],
                                 synthetic_candidates, spec, ceiling)
    assert direct["objective"] == pytest.approx(result["best_objective"])
    assert result["history"][-1]["best_objective"] == result["best_objective"]


def test_ga_reproducible(synthetic_candidates):
    spec = derive_spec()[0]
    ceiling = power_ceiling(synthetic_candidates)
    a = run_ga(synthetic_candidates, spec, ceiling, seed=4)
    b = run_ga(synthetic_candidates, spec, ceiling, seed=4)
    assert a["best_chromosome"] == b["best_chromosome"]
    assert a["history"] == b["history"]


def test_ga_zero_generations_is_initial_population(real_setup):
    cand, spec, ceiling = real_setup
    result = run_ga(cand, spec, ceiling, pop_size=5, generations=0, seed=5)
    assert result["n_evaluations"] == 5
    assert len(result["history"]) == 1


def test_ga_invalid_parameters(real_setup):
    cand, spec, ceiling = real_setup
    with pytest.raises(ValueError):
        run_ga(cand, spec, ceiling, pop_size=1)
    with pytest.raises(ValueError):
        run_ga(cand, spec, ceiling, generations=-1)
    with pytest.raises(ValueError):
        run_ga(cand, spec, ceiling, pop_size=10, n_elite=10)
