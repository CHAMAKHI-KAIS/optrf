import pandas as pd

for filename in [
    "data/components.csv",
    "data/components_synthetic.csv",
]:
    df = pd.read_csv(filename)

    df["power_type"] = "dc"

    df.loc[
        df["stage"].isin(["RF_filter", "IF_filter"]),
        "power_type"
    ] = "none"

    df.loc[
        df["stage"] == "mixer",
        "power_type"
    ] = "lo_drive"

    df.to_csv(filename, index=False)

    print(f"Updated: {filename}")
    print(df.groupby(["stage", "power_type"]).size())