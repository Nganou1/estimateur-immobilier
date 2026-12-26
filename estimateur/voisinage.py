"""Prix des ventes voisines, résumés sur une grille de 100 m.

Chaque valeur combine au moins 15 ventes proches du même type de bien : aucune vente individuelle n'est conservée.
Le pas de 100 m absorbe aussi l'écart entre l'adresse saisie et le centre de la parcelle, seul connu dans les données.
"""
import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree

PAS = 0.1            # km
VOISINS = 60
VOISINS_MIN = 15
RAYON_CARTE = 0.5    # km autour des ventes connues
# surfaces repères : le prix au m² d'un studio n'est pas celui d'un cinq-pièces de la même rue
SURFACES = {0: np.log([30, 48, 66, 90]), 1: np.log([70, 95, 125, 180])}
COLONNES = ["voisins_15", "voisins_50", "distance_voisins", "voisins_surface"]


def en_km(longitude, latitude) -> np.ndarray:
    x = (np.asarray(longitude, float) - 2.0) * 111.32 * np.cos(np.radians(48.85))
    return np.c_[x, (np.asarray(latitude, float) - 48.85) * 111.32]


def _cases(points):
    return np.round(points / PAS).astype(int)


def _resumer(ref: pd.DataFrame, maison: int, points: np.ndarray, exclure=None) -> np.ndarray:
    """Pour chaque point : médianes des 15 et 50 ventes proches, distance à la 15e, et un prix par surface repère."""
    log_pm2, log_s = np.log(ref["prix_m2"].to_numpy()), np.log(ref["surface"].to_numpy(float))
    k = VOISINS + (exclure is not None)
    dist, qui = KDTree(en_km(ref["longitude"], ref["latitude"])).query(points, k=k)
    if exclure is not None:  # à l'apprentissage, une vente ne doit pas voir son propre prix
        dist = np.where(ref.index.to_numpy()[qui] == np.asarray(exclure)[:, None], np.inf, dist)
        ordre = np.argsort(dist, axis=1, kind="stable")[:, :VOISINS]
        dist, qui = np.take_along_axis(dist, ordre, 1), np.take_along_axis(qui, ordre, 1)
    y, d15 = log_pm2[qui], dist[:, VOISINS_MIN - 1]
    sortie = [np.median(y[:, :VOISINS_MIN], axis=1), np.median(y[:, :50], axis=1), d15]
    for s in SURFACES[maison]:
        poids = np.exp(-dist / (0.15 + d15[:, None])) * np.exp(-np.abs(log_s[qui] - s) / 0.3) + 1e-9
        sortie.append((poids * y).sum(1) / poids.sum(1))
    return np.stack(sortie, axis=1)


def _finir(resume: np.ndarray, maison: int, surfaces: np.ndarray) -> np.ndarray:
    prix_surface = [np.interp(np.log(s), SURFACES[maison], r[3:]) for s, r in zip(surfaces, resume)]
    return np.c_[resume[:, :3], prix_surface]


def _par_type(biens, calcul) -> pd.DataFrame:
    sortie = np.full((len(biens), len(COLONNES)), np.nan)
    for maison in (0, 1):
        i = np.flatnonzero(biens["maison"].to_numpy() == maison)
        if len(i):
            b = biens.iloc[i]
            sortie[i] = _finir(calcul(b, maison, _cases(en_km(b["longitude"], b["latitude"]))), maison,
                               b["surface"].to_numpy(float))
    return pd.DataFrame(sortie, columns=COLONNES, index=biens.index)


def depuis_ventes(ventes: pd.DataFrame, biens: pd.DataFrame, exclure_soi=False) -> pd.DataFrame:
    """Calcul direct, pour l'apprentissage et l'évaluation."""
    return _par_type(biens, lambda b, m, cases: _resumer(ventes[ventes["maison"] == m], m, cases * PAS,
                                                         b.index if exclure_soi else None))


def construire_carte(ventes: pd.DataFrame) -> dict:
    """Résumés précalculés autour des ventes : c'est tout ce que l'application embarque."""
    r = int(RAYON_CARTE / PAS)
    decalages = np.array([(i, j) for i in range(-r, r + 1) for j in range(-r, r + 1) if i * i + j * j <= r * r])
    carte = {}
    for maison in (0, 1):
        ref = ventes[ventes["maison"] == maison]
        centres = np.unique(_cases(en_km(ref["longitude"], ref["latitude"])), axis=0)
        cases = np.unique((centres[:, None] + decalages).reshape(-1, 2), axis=0)
        carte[maison] = {"cases": cases.astype(np.int16), "resume": _resumer(ref, maison, cases * PAS).astype(np.float32)}
    return carte


def depuis_carte(carte: dict, biens: pd.DataFrame) -> pd.DataFrame:
    def calcul(b, maison, cases):
        _, qui = KDTree(carte[maison]["cases"].astype(float)).query(cases.astype(float), k=1)
        return carte[maison]["resume"][qui[:, 0]].astype(float)
    return _par_type(biens, calcul)
