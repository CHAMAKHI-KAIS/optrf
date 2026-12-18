"""
SYNTHETIC catalogue - exhaustive search (ground truth for the GA).

Evaluates every chromosome of data/components_synthetic.csv with the same
model and objective as the GA. Results are SYNTHETIC: they test the
optimisation algorithms and say nothing about real receivers.

Usage:
    python -m scripts.bruteforcesynthetic            # derived WCDMA spec
    python -m scripts.bruteforcesynthetic stress     # SYN-STRESS-1 (experimental)
"""

import sys

import time
from itertools import product
from pathlib import Path

import pandas as pd

from rfopt.components import load_components
from rfopt.core import power_ceiling
from rfopt.ga import (
    STAGE_ORDER, build_candidates, gene_sizes, search_space_size,
    decode, evaluate_chromosome,
)
from rfopt.standards import derive_spec, stress_spec

W_MW_PER_DB = 100.0
TOP_N = 50

df = load_components("data/components_synthetic.csv")
candidates = build_candidates(df)
scenario = sys.argv[1] if len(sys.argv) > 1 else "derived"
if scenario == "derived":
    spec, _ = derive_spec()
elif scenario == "stress":
    spec = stress_spec("SYN-STRESS-1")
else:
    raise SystemExit(f"Unknown scenario: {scenario} (use 'derived' or 'stress')")
p_ceiling = power_ceiling(candidates)

sizes = gene_sizes(candidates)
print(f"=== SYNTHETIC catalogue - brute force - scenario: {spec.name} ===")
print(f"Gene sizes: {sizes}  ->  {search_space_size(candidates)} chains")
print(f"Spec: NF <= {spec.NF_max:.2f} dB, IIP3 >= {spec.IIP3_min:.2f} dBm, "
      f"G = {spec.G_target} +/- {spec.G_tol} dB")
print(f"Power ceiling: {p_ceiling:.1f} mW  |  w = {W_MW_PER_DB} mW/dB\n")

start = time.perf_counter()
rows = []

for chrom in product(*(range(n) for n in sizes)):
    chrom = list(chrom)
    r = evaluate_chromosome(chrom, candidates, spec, p_ceiling, W_MW_PER_DB)
    rows.append({
        "chromosome": str(chrom),
        "gain_dB": r["gain_dB"],
        "NF_dB": r["NF_dB"],
        "IIP3_dBm": r["IIP3_dBm"],
        "power_mW": r["power_mW"],
        "feasible": r["feasible"],
        "violation_dB": r["violation_dB"],
        "objective": r["objective"],
    })

elapsed = time.perf_counter() - start

table = pd.DataFrame(rows).sort_values("objective", kind="stable")
best = table["objective"].iloc[0]
n_feasible = int(table["feasible"].sum())
n_optimal = int((table["objective"] == best).sum())

print(f"Evaluation time: {elapsed:.2f} s "
      f"({1e6 * elapsed / len(table):.1f} us per chain)")
print(f"Feasible chains: {n_feasible} / {len(table)} "
      f"({100 * n_feasible / len(table):.2f} %)")
print(f"Best objective (= min DC power): {best:.2f} mW")
print(f"Chains sharing that optimum: {n_optimal}")

best_chain = decode(eval(table["chromosome"].iloc[0]), candidates)
print("\nOne optimal chain:")
for stage, comp in zip(STAGE_ORDER, best_chain):
    print(f"  {stage:<10} {comp['part']}")

print(f"\nTop {TOP_N}:")
print(table.head(TOP_N).to_string(index=False))

Path("results").mkdir(exist_ok=True)
table.head(TOP_N).to_csv(f"results/synthetic_bruteforce_{scenario}_top.csv", index=False)
pd.DataFrame([{
    "catalogue": "SYNTHETIC",
    "scenario": spec.name,
    "chains": len(table),
    "feasible": n_feasible,
    "best_objective_mW": best,
    "n_optimal_chains": n_optimal,
    "w_mW_per_dB": W_MW_PER_DB,
    "p_ceiling_mW": p_ceiling,
    "time_s": elapsed,
}]).to_csv(f"results/synthetic_bruteforce_{scenario}_summary.csv", index=False)
print(f"\nSaved results/synthetic_bruteforce_{scenario}_top.csv and _summary.csv")
