"""Rapprochement entre une vente (DVF) et le diagnostic énergétique du logement (ADEME).

Les deux bases n'ont pas d'identifiant commun. On rapproche par commune, type de bien, adresse ou distance, et surface,
en n'acceptant que des DPE établis avant la vente : c'est l'information dont dispose réellement un vendeur.
"""
import unicodedata

import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree

from .voisinage import en_km

CLASSES = "ABCDEFG"
ANNEE_MIN = 1850          # en deçà, l'ancienneté ne change plus rien au prix
# l'année exacte manque souvent, la période presque jamais : on prend alors le milieu de la période
PERIODES = {"avant 1948": 1930, "1948-1974": 1965, "1975-1977": 1976, "1978-1982": 1980, "1983-1988": 1986,
            "1989-2000": 1994, "2001-2005": 2003, "2006-2012": 2009, "2013-2021": 2017, "après 2021": 2023}
COLONNES = ["classe_energie", "annee_construction"]
RAYON = 0.06             # km entre l'adresse du DPE et le centre de la parcelle vendue
ECART_SURFACE = 0.12     # la surface du cadastre et la surface habitable diffèrent souvent un peu
ANNEES_AVANT, JOURS_APRES = 5, 15
_VIDES = {"DE", "DU", "DES", "LA", "LE", "LES", "L", "D", "A", "AU", "AUX", "ET", "EN", "SUR", "SOUS",
          "RUE", "AV", "AVENUE", "BD", "BOULEVARD", "ALL", "ALLEE", "ALLEES", "IMP", "IMPASSE", "PL", "PLACE", "CHE",
          "CHEMIN", "RTE", "ROUTE", "SQ", "SQUARE", "RES", "RESIDENCE", "CRS", "COURS", "QU", "QUAI", "SEN", "SENTE",
          "VLA", "VILLA", "HAM", "HAMEAU", "LOT", "PAS", "PASSAGE", "GR", "GRANDE", "ST", "SAINT", "STE", "SAINTE",
          "GENERAL", "GAL", "MARECHAL", "MAL", "DOCTEUR", "DR", "PRESIDENT", "PDT"}


def mots(nom) -> frozenset:
    """Mots significatifs d'un nom de voie, sans accents ni abréviations."""
    if not isinstance(nom, str):
        return frozenset()
    t = unicodedata.normalize("NFKD", nom.upper()).encode("ascii", "ignore").decode()
    t = "".join(c if c.isalnum() else " " for c in t)
    return frozenset(m for m in t.split() if m not in _VIDES)


def lire_dpe(chemin) -> pd.DataFrame:
    colonnes = ["date_etablissement_dpe", "etiquette_dpe", "annee_construction", "periode_construction", "type_batiment",
                "surface_habitable_logement", "code_insee_ban", "_geopoint", "numero_voie_ban", "nom_rue_ban"]
    d = pd.read_csv(chemin, usecols=colonnes, dtype={"code_insee_ban": str, "numero_voie_ban": str}, low_memory=False)
    d = d[d["type_batiment"].isin(["maison", "appartement"]) & d["etiquette_dpe"].isin(list(CLASSES))]
    d = d.dropna(subset=["_geopoint", "surface_habitable_logement", "code_insee_ban"])
    gps = d["_geopoint"].str.split(",", expand=True).astype(float)
    r = pd.DataFrame({"date": pd.to_datetime(d["date_etablissement_dpe"], errors="coerce"),
                      "maison": (d["type_batiment"] == "maison").astype(int), "code_commune": d["code_insee_ban"],
                      "surface": d["surface_habitable_logement"], "latitude": gps[0], "longitude": gps[1],
                      "numero": pd.to_numeric(d["numero_voie_ban"].str.extract(r"^(\d+)")[0], errors="coerce"),
                      "mots": d["nom_rue_ban"].map(mots),
                      "classe_energie": d["etiquette_dpe"].map({c: i + 1 for i, c in enumerate(CLASSES)}).astype(float),
                      "annee_construction": pd.to_numeric(d["annee_construction"], errors="coerce")
                      .fillna(d["periode_construction"].map(PERIODES))})
    r.loc[~r["annee_construction"].between(1000, 2026), "annee_construction"] = np.nan
    r["annee_construction"] = r["annee_construction"].clip(lower=ANNEE_MIN)
    return r.dropna(subset=["date"]).reset_index(drop=True)


def rapprocher(ventes: pd.DataFrame, dpe: pd.DataFrame) -> pd.DataFrame:
    """Meilleur DPE de chaque vente, ou des valeurs manquantes. Index identique à celui des ventes."""
    sortie = pd.DataFrame(np.nan, index=ventes.index, columns=COLONNES + ["qualite"])
    for maison in (0, 1):
        v, d = ventes[ventes["maison"] == maison], dpe[dpe["maison"] == maison].reset_index(drop=True)
        if v.empty or d.empty:
            continue
        proches = KDTree(en_km(d["longitude"], d["latitude"])).query_radius(en_km(v["longitude"], v["latitude"]), RAYON,
                                                                           return_distance=True)
        ds, dd, dn, dc, dm = (d[c].to_numpy() for c in ("surface", "date", "numero", "code_commune", "mots"))
        valeurs = d[COLONNES].to_numpy(float)
        lignes = zip(v.index, *proches, v["surface"], v["date"].to_numpy(),
                     pd.to_numeric(v["adresse_numero"], errors="coerce"), v["adresse_nom_voie"].map(mots), v["code_commune"])
        for ident, qui, dist, s, quand, num, mv, com in lignes:
            if not len(qui):
                continue
            adresse = (dn[qui] == num) & (dc[qui] == com)
            if adresse.any() and mv:
                adresse[adresse] = [bool(mv & m) for m in dm[qui[adresse]]]
                if adresse.any():     # l'année est celle du bâtiment : les autres diagnostics de l'adresse la donnent
                    sortie.loc[ident, "annee_construction"] = np.median(valeurs[qui[adresse], 1])
            jours = (quand - dd[qui]) / np.timedelta64(1, "D")
            ecart = np.abs(ds[qui] / s - 1)
            ok = (jours >= -JOURS_APRES) & (jours <= 365 * ANNEES_AVANT) & (ecart <= ECART_SURFACE) & (dc[qui] == com)
            if not ok.any():
                continue
            qui, dist, jours, ecart = qui[ok], dist[ok], jours[ok], ecart[ok]
            rue = np.array([bool(mv & m) for m in dm[qui]])
            meme = rue & (dn[qui] == num)
            if not meme.any():
                continue                              # même adresse exigée : la proximité seule se trompe de voisin
            qui, jours, ecart = qui[meme], jours[meme], ecart[meme]
            k = np.lexsort((np.abs(jours), np.round(ecart / 0.02)))[0]   # surface d'abord, puis DPE le plus récent
            sortie.loc[ident, COLONNES] = valeurs[qui[k]]
            sortie.loc[ident, "qualite"] = ecart[k]
    return sortie
