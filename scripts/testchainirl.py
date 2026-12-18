from rfopt.components import load_components, select_chain
from rfopt.core import evaluate_receiver
from rfopt.standards import derive_spec

# Load real catalogue
df = load_components("data/components.csv")

# Select one component per stage
selections = {
    "RF_filter": {"part": "AM2140B205"},
    "LNA": {"part": "HMC618A", "config": "Vdd5V_Rb470"},
    "mixer": {"part": "HMC213B", "config": "LO13dBm"},
    "IF_filter": {"part": "HD34358"},
    "IF_amp": {"part": "CMA-63+"},
}

chain = select_chain(df, selections)

# Derive WCDMA specifications
spec, assumptions = derive_spec()

# Evaluate receiver
result = evaluate_receiver(chain, spec)

print("\n=== RECEIVER PERFORMANCE ===")

for key, value in result.items():
    print(f"{key}: {value}")

print("\n=== WCDMA TARGETS ===")
print(f"Maximum NF: {spec.NF_max:.2f} dB")
print(f"Minimum IIP3: {spec.IIP3_min:.2f} dBm")
print(f"Target gain: {spec.G_target:.2f} dB")