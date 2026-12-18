from itertools import product
import pandas as pd

from rfopt.components import load_components
from rfopt.core import (
    evaluate_receiver, constraint_violation, objective, power_ceiling
)
from rfopt.standards import derive_spec

df = load_components("data/components.csv")

# Exclude MAX2641: not characterized at 2140 MHz
candidates = {
    stage: df[df["stage"] == stage].to_dict("records")
    for stage in [
        "RF_filter", "LNA", "mixer", "IF_filter", "IF_amp"
    ]
}

candidates["LNA"] = [
    c for c in candidates["LNA"]
    if c["part"] != "MAX2641"
]

spec, assumptions = derive_spec()

# Offset penalty: weight in mW per dB of constraint violation.
# It only ranks infeasible chains; it cannot change the feasible optimum.
W_MW_PER_DB = 100.0
p_ceiling = power_ceiling(candidates)
print(f"Power ceiling: {p_ceiling:.1f} mW  |  w = {W_MW_PER_DB} mW/dB\n")

results = []

for combination in product(*candidates.values()):
    evaluation = evaluate_receiver(list(combination), spec)

    results.append({
        "components": " + ".join(
    f"{c['part']} ({c['config']})"
    if pd.notna(c["config"])
    else c["part"]
    for c in combination
),
        "gain_dB": evaluation["gain_dB"],
        "NF_dB": evaluation["NF_dB"],
        "IIP3_dBm": evaluation["IIP3_dBm"],
        "power_mW": evaluation["power_mW"],
        "feasible": evaluation["feasible"],
        "violation_dB": constraint_violation(evaluation, spec)["total"],
        "objective": objective(
            evaluation, spec, p_ceiling, W_MW_PER_DB
        ),
    })

table = pd.DataFrame(results)

# Lower objective = better (feasible first, then lower DC power)
table = table.sort_values("objective")

print(table.to_string(index=False))
print(f"\nConfigurations evaluated: {len(table)}")
table.to_csv(
    "results/phase1_real_comparison.csv",
    index=False
)

print(f"\nFeasible configurations: {table['feasible'].sum()}")
print("Results saved to results/phase1_real_comparison.csv")