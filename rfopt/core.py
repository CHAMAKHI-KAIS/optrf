"""Calculs fondamentaux de la chaîne RF."""

import numpy as np


def total_gain(stages):
    """Gain total de la chaîne en dB."""
    return sum(stage["gain_dB"] for stage in stages)


def cascade_nf(stages):
    """Facteur de bruit total selon la formule de Friis."""

    gains = [
        10 ** (stage["gain_dB"] / 10)
        for stage in stages
    ]

    noise_factors = [
        10 ** (stage["NF_dB"] / 10)
        for stage in stages
    ]

    total = noise_factors[0]
    cumulative_gain = gains[0]

    for i in range(1, len(stages)):
        total += (noise_factors[i] - 1) / cumulative_gain
        cumulative_gain *= gains[i]

    return 10 * np.log10(total)

#cascade iip3

def cascade_iip3(stages):
    """IIP3 total de la chaîne en dBm."""

    gains = [
        10 ** (stage["gain_dB"] / 10)
        for stage in stages
    ]

    iip3_values = [
        10 ** (stage["IIP3_dBm"] / 10)
        for stage in stages
    ]

    cumulative_gain = 1.0
    inverse_iip3 = 0.0

    for gain, iip3 in zip(gains, iip3_values):
        inverse_iip3 += cumulative_gain / iip3
        cumulative_gain *= gain

    return 10 * np.log10(1 / inverse_iip3)
def total_dc_power(stages):
    """Consommation totale DC en mW."""

    return sum(
        stage["power_mW"]
        for stage in stages
        if stage["power_type"] == "dc"
    )
#attenuation filtre
def filter_attenuation(stage, frequency):
    """Retourne l'atténuation connue du filtre en dB."""

    if stage["stage"] not in ["RF_filter", "IF_filter"]:
        return 0.0

    rejection_column = {
        "image": "rej_image_dB",
        "10MHz": "rej_10MHz_dB",
        "20MHz": "rej_20MHz_dB",
    }

    if frequency not in rejection_column:
        raise ValueError(f"Fréquence inconnue : {frequency}")

    value = stage.get(rejection_column[frequency])

    if value is None or np.isnan(value):
        return None

    return float(value)

#ta9yiim team

def evaluate_receiver(stages, spec):
    """Évalue la conformité d'une chaîne RF."""

    gain = total_gain(stages)
    nf = cascade_nf(stages)
    iip3 = cascade_iip3(stages)
    power = total_dc_power(stages)

    results = {
        "gain_dB": gain,
        "NF_dB": nf,
        "IIP3_dBm": iip3,
        "power_mW": power,
        "gain_ok": abs(gain - spec.G_target) <= spec.G_tol,
        "NF_ok": nf <= spec.NF_max,
        "IIP3_ok": iip3 >= spec.IIP3_min,
    }

    results["feasible"] = all([
        results["gain_ok"],
        results["NF_ok"],
        results["IIP3_ok"],
    ])

    return results

# ---------------------------------------------------------------
# Fonction objectif (pénalité décalée / "offset penalty")
# ---------------------------------------------------------------

def constraint_violation(results, spec):
    """Distance à la faisabilité, en dB (0 = toutes contraintes respectées)."""

    v_gain = max(0.0, abs(results["gain_dB"] - spec.G_target) - spec.G_tol)
    v_nf = max(0.0, results["NF_dB"] - spec.NF_max)
    v_iip3 = max(0.0, spec.IIP3_min - results["IIP3_dBm"])

    return {
        "gain": v_gain,
        "NF": v_nf,
        "IIP3": v_iip3,
        "total": v_gain + v_nf + v_iip3,
    }


def objective(results, spec, p_ceiling_mW, w_mW_per_dB=100.0):
    """
    Valeur à minimiser.

    - Configuration faisable   : puissance DC (mW).
    - Configuration infaisable : p_ceiling_mW + w * violation (dB).

    p_ceiling_mW doit être supérieure à la puissance de toute chaîne
    possible : ainsi une chaîne faisable bat toujours une chaîne
    infaisable, quelle que soit la valeur de w.
    """

    if p_ceiling_mW <= 0:
        raise ValueError("p_ceiling_mW doit être positive.")
    if w_mW_per_dB <= 0:
        raise ValueError("w_mW_per_dB doit être positif.")

    v = constraint_violation(results, spec)["total"]

    if v == 0.0:
        return results["power_mW"]

    return p_ceiling_mW + w_mW_per_dB * v


def power_ceiling(candidates):
    """
    Borne supérieure de la puissance DC d'une chaîne (mW).

    candidates : dict {étage: [composants]}.
    Somme, étage par étage, de la plus forte puissance DC disponible
    (les composants non "dc" comptent pour 0 mW). Aucune chaîne
    construite à partir de ces candidats ne peut la dépasser.
    """

    ceiling = 0.0

    for stage, components in candidates.items():
        if not components:
            raise ValueError(f"Aucun candidat pour l'étage : {stage}")

        ceiling += max(
            c["power_mW"] if c["power_type"] == "dc" else 0.0
            for c in components
        )

    return ceiling
