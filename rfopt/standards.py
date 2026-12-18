
"""
Définition des normes radio et dérivation des spécifications système.
Les hypothèses expérimentales sont explicitement identifiées.
"""

from dataclasses import dataclass
import numpy as np

# Bruit thermique à T0 = 290 K, en dBm/Hz
KT0_DBM_HZ = -174.0


@dataclass
class Spec:
    """Contraintes globales imposées au récepteur."""
    name: str
    NF_max: float
    IIP3_min: float
    G_target: float
    G_tol: float = 1.0


STANDARDS = {
    "WCDMA-B1": {
        "band": "2110-2170 MHz",
        "ref_bandwidth_hz": 3.84e6,

        # 3GPP TS 25.101, clause 7.3
        "sens_dbm": -117.0,

        # 3GPP TS 25.101, clause 7.4
        "max_input_dbm": -25.0,

        # 3GPP TS 25.101, clause 7.8
        "im_wanted_dbm": -114.0,
        "im_int_dbm": -46.0,
        "im_offsets_hz": (10e6, 20e6),

        # À vérifier dans la version actuelle de TS 25.101, clause 7.5
        "adjacent_channel_interferer_dbm": None,

        # Hypothèses de calcul, pas des valeurs normatives directes
        "snr_req_db": -20.0,
        "im3_max_dbm": -103.0,

        # À justifier selon l'ADC et le niveau FI choisi
        "G_target": 25.0,
    }
}


def derive_spec(
    std_name="WCDMA-B1",
    bandwidth_hz=3.84e6,
    nf_margin=2.0,
    ip3_margin=2.0,
):
    """
    Dérive NF_max et IIP3_min à partir des paramètres radio.

    Les marges sont des marges de conception :
    elles rendent les contraintes plus strictes.
    """

    if std_name not in STANDARDS:
        raise ValueError(f"Norme inconnue : {std_name}")

    if bandwidth_hz <= 0:
        raise ValueError("La bande passante doit être positive.")

    if nf_margin < 0 or ip3_margin < 0:
        raise ValueError("Les marges doivent être positives ou nulles.")

    s = STANDARDS[std_name]

    # NF maximale : bilan thermique et SNR requis
    noise_floor = KT0_DBM_HZ + 10 * np.log10(bandwidth_hz)

    nf_norm = (
        s["sens_dbm"] - noise_floor - s["snr_req_db"]
    )

    # IIP3 minimale : modèle d'intermodulation d'ordre 3
    iip3_norm = (
        3 * s["im_int_dbm"] - s["im3_max_dbm"]
    ) / 2

    spec = Spec(
        name=std_name,
        NF_max=float(nf_norm - nf_margin),
        IIP3_min=float(iip3_norm + ip3_margin),
        G_target=s["G_target"],
        G_tol=1.0,
    )

    assumptions = {
        "standard": std_name,
        "frequency_band": s["band"],
        "bandwidth_hz": bandwidth_hz,
        "sensitivity_dbm": s["sens_dbm"],
        "thermal_noise_density_dbm_hz": KT0_DBM_HZ,
        "required_snr_db": s["snr_req_db"],
        "NF_design_margin_db": nf_margin,
        "intermod_wanted_dbm": s["im_wanted_dbm"],
        "interferer_dbm": s["im_int_dbm"],
        "IM3_max_assumption_dbm": s["im3_max_dbm"],
        "IIP3_design_margin_db": ip3_margin,
        "maximum_input_dbm": s["max_input_dbm"],
        "adjacent_interferer_dbm": s["adjacent_channel_interferer_dbm"],
        "gain_target_db": s["G_target"],
    }

    return spec, assumptions

# ---------------------------------------------------------------
# Scénarios expérimentaux ("stress") pour tester les algorithmes.
# Ce NE SONT PAS des exigences 3GPP : ce sont des paramètres choisis
# expérimentalement pour rendre les contraintes NF et IIP3 actives sur
# le catalogue SYNTHÉTIQUE (avec la spec dérivée, seul le gain est
# limitant). Ne jamais les présenter comme une norme WCDMA.
# ---------------------------------------------------------------

STRESS_SCENARIOS = {
    "SYN-STRESS-1": {"NF_max": 5.0, "IIP3_min": 0.0,
                     "G_target": 25.0, "G_tol": 1.0},
}


def stress_spec(name="SYN-STRESS-1"):
    """Spec expérimentale (non normative) pour tester l'optimisation."""

    if name not in STRESS_SCENARIOS:
        raise ValueError(f"Scénario inconnu : {name}")

    s = STRESS_SCENARIOS[name]

    return Spec(
        name=f"{name} (experimental, not 3GPP)",
        NF_max=s["NF_max"],
        IIP3_min=s["IIP3_min"],
        G_target=s["G_target"],
        G_tol=s["G_tol"],
    )
