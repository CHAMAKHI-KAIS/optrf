"""
Algorithme génétique : représentation des chromosomes.

Un chromosome est une liste de 5 entiers, un par étage, dans l'ordre
physique de la chaîne :

    [rf_filter_index, lna_index, mixer_index, if_filter_index, if_amp_index]

Chaque entier est l'indice du composant choisi dans la liste des
candidats de cet étage. Un chromosome valide désigne donc toujours une
chaîne complète de 5 composants réels du catalogue : il ne peut pas
exister d'étage manquant ni de composant inventé.
"""

import numpy as np

from rfopt.core import evaluate_receiver, constraint_violation, objective

STAGE_ORDER = ["RF_filter", "LNA", "mixer", "IF_filter", "IF_amp"]


def build_candidates(df, exclude_parts=()):
    """
    Liste des candidats par étage, dans l'ordre physique.

    exclude_parts : références à écarter (ex. composant non caractérisé
    à la fréquence de travail).
    """

    candidates = {}

    for stage in STAGE_ORDER:
        rows = df[
            (df["stage"] == stage) & (~df["part"].isin(exclude_parts))
        ]

        if rows.empty:
            raise ValueError(f"Aucun candidat pour l'étage : {stage}")

        candidates[stage] = rows.to_dict("records")

    return candidates


def gene_sizes(candidates):
    """Nombre de choix possibles pour chaque gène."""
    return [len(candidates[stage]) for stage in STAGE_ORDER]


def search_space_size(candidates):
    """Nombre total de chaînes possibles (produit des tailles)."""
    return int(np.prod(gene_sizes(candidates)))


def is_valid(chromosome, candidates):
    """Vrai si le chromosome a 5 gènes entiers, chacun dans ses bornes."""

    sizes = gene_sizes(candidates)

    if len(chromosome) != len(sizes):
        return False

    return all(
        isinstance(gene, (int, np.integer)) and 0 <= gene < size
        for gene, size in zip(chromosome, sizes)
    )


def random_chromosome(candidates, rng):
    """Chromosome aléatoire uniforme (rng = np.random.default_rng(seed))."""
    return [int(rng.integers(0, size)) for size in gene_sizes(candidates)]


def decode(chromosome, candidates):
    """Chromosome -> liste des 5 composants, dans l'ordre du signal."""

    if not is_valid(chromosome, candidates):
        raise ValueError(f"Chromosome invalide : {chromosome}")

    return [
        candidates[stage][gene]
        for stage, gene in zip(STAGE_ORDER, chromosome)
    ]


def evaluate_chromosome(chromosome, candidates, spec, p_ceiling_mW,
                        w_mW_per_dB=100.0):
    """
    Évalue un chromosome avec le modèle de cascade RF.

    Retourne les résultats de evaluate_receiver, complétés par
    "violation_dB" et "objective" (valeur à minimiser).
    """

    stages = decode(chromosome, candidates)
    results = evaluate_receiver(stages, spec)

    results["violation_dB"] = constraint_violation(results, spec)["total"]
    results["objective"] = objective(
        results, spec, p_ceiling_mW, w_mW_per_dB
    )

    return results


# ---------------------------------------------------------------
# Opérateur 1 : sélection par tournoi
# ---------------------------------------------------------------

def tournament_select(scores, k, rng):
    """
    Sélection par tournoi (minimisation).

    Tire k individus distincts au hasard (sans remise) et retourne
    l'indice de celui qui a le plus petit objectif.

    k règle la pression de sélection : k = 1 -> sélection aléatoire,
    k = taille de la population -> on prend toujours le meilleur.
    """

    n = len(scores)

    if not 1 <= k <= n:
        raise ValueError(f"k doit être entre 1 et {n} (reçu {k}).")

    competitors = rng.choice(n, size=k, replace=False)
    winner = competitors[np.argmin(np.asarray(scores)[competitors])]

    return int(winner)


def select_parent(population, scores, k, rng):
    """Retourne une copie du chromosome gagnant du tournoi."""
    return list(population[tournament_select(scores, k, rng)])


# ---------------------------------------------------------------
# Opérateur 2 : croisement uniforme
# ---------------------------------------------------------------

def uniform_crossover(parent_a, parent_b, rng, pc=0.9):
    """
    Croisement uniforme entre deux parents.

    Avec la probabilité pc, chaque gène est échangé indépendamment
    (probabilité 1/2) : l'enfant 1 prend le gène de A ou de B, l'enfant 2
    prend l'autre. Sinon (probabilité 1 - pc), les enfants sont des
    copies des parents.

    Chaque gène reste à sa position (un gène = un étage), donc deux
    parents valides donnent toujours deux enfants valides.
    """

    if not 0.0 <= pc <= 1.0:
        raise ValueError(f"pc doit être entre 0 et 1 (reçu {pc}).")
    if len(parent_a) != len(parent_b):
        raise ValueError("Les parents doivent avoir la même longueur.")

    child_1, child_2 = list(parent_a), list(parent_b)

    if rng.random() >= pc:
        return child_1, child_2

    swap = rng.random(len(parent_a)) < 0.5

    for i in np.flatnonzero(swap):
        child_1[i], child_2[i] = child_2[i], child_1[i]

    return child_1, child_2


# ---------------------------------------------------------------
# Opérateur 3 : mutation par réinitialisation aléatoire
# ---------------------------------------------------------------

def mutate(chromosome, candidates, rng, pm=None):
    """
    Mutation par réinitialisation aléatoire ("random reset").

    Chaque gène mute indépendamment avec la probabilité pm
    (par défaut 1/L, L = nombre de gènes : une mutation en moyenne).
    Un gène muté prend une valeur tirée uniformément parmi les AUTRES
    candidats de son étage : la mutation change donc toujours le
    composant. Un étage à un seul candidat ne peut pas muter.

    Retourne un nouveau chromosome ; l'original n'est pas modifié.
    """

    sizes = gene_sizes(candidates)

    if pm is None:
        pm = 1.0 / len(sizes)
    if not 0.0 <= pm <= 1.0:
        raise ValueError(f"pm doit être entre 0 et 1 (reçu {pm}).")
    if not is_valid(chromosome, candidates):
        raise ValueError(f"Chromosome invalide : {chromosome}")

    child = list(chromosome)
    mutate_gene = rng.random(len(sizes)) < pm

    for i, size in enumerate(sizes):
        if mutate_gene[i] and size > 1:
            # uniform over the size - 1 other values
            new = int(rng.integers(0, size - 1))
            if new >= child[i]:
                new += 1
            child[i] = new

    return child
