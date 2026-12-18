from itertools import product
import pandas as pd

from rfopt.components import load_components
from rfopt.core import evaluate_receiver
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
    })

table = pd.DataFrame(results)

table = table.sort_values(
    ["feasible", "power_mW"],
    ascending=[False, True]
)

print(table.to_string(index=False))
print(f"\nConfigurations evaluated: {len(table)}")
table.to_csv(
    "results/phase1_real_comparison.csv",
    index=False
)

print(f"\nFeasible configurations: {table['feasible'].sum()}")
print("Results saved to results/phase1_real_comparison.csv")