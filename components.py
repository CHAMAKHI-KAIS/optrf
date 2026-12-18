
"""Chargement et validation des catalogues de composants RF."""

from pathlib import Path
import pandas as pd

REQUIRED_STAGES = {
    "RF_filter",
    "LNA",
    "mixer",
    "IF_filter",
    "IF_amp",
}

REQUIRED_COLUMNS = {
    "stage", "part", "gain_dB", "NF_dB",
    "IIP3_dBm", "power_mW", "freq_MHz",
    "supply_V", "current_mA",
}


def load_components(csv_path):
    """Charge un catalogue et vérifie sa structure."""

    path = Path(csv_path)

    if not path.exists():
        raise FileNotFoundError(f"Catalogue introuvable : {path}")

    df = pd.read_csv(path)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"Colonnes manquantes : {missing_columns}")

    found_stages = set(df["stage"].dropna().unique())
    missing_stages = REQUIRED_STAGES - found_stages

    if missing_stages:
        raise ValueError(f"Étages manquants : {missing_stages}")

    numeric_columns = [
        "gain_dB", "NF_dB", "IIP3_dBm",
        "power_mW", "freq_MHz", "supply_V", "current_mA",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


def show_catalogue_summary(df):
    """Affiche le nombre de composants disponibles par étage."""

    print("Résumé du catalogue :")
    print(df.groupby("stage")["part"].count())

    print("\nValeurs numériques manquantes :")
    print(df.isna().sum())

#partie ta3 selection ta3 components ml csv b rows
def select_chain(df, selections):
    """Construit une chaîne RF avec composants et configurations."""

    stages = [
        "RF_filter",
        "LNA",
        "mixer",
        "IF_filter",
        "IF_amp",
    ]

    chain = []

    for stage in stages:
        selection = selections[stage]

        matches = df[
            (df["stage"] == stage) &
            (df["part"] == selection["part"])
        ]

        if "config" in selection:
            matches = matches[
                matches["config"] == selection["config"]
            ]

        if matches.empty:
            raise ValueError(
                f"Composant/configuration introuvable : {selection}"
            )

        chain.append(matches.iloc[0].to_dict())

    return chain