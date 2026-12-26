"""Du fichier DVF brut (une ligne par local et par parcelle) à une ligne par vente de logement."""
from pathlib import Path

import numpy as np
import pandas as pd

SURFACE_MIN, SURFACE_MAX = 10, 400
PRIX_MIN = 20_000
PRIX_M2_MIN, PRIX_M2_MAX = 1_000, 15_000

COLONNES = ["id_mutation", "date_mutation", "nature_mutation", "valeur_fonciere", "code_commune", "nom_commune",
            "id_parcelle", "lot1_numero", "type_local", "surface_reelle_bati", "nombre_pieces_principales",
            "code_nature_culture", "surface_terrain", "longitude", "latitude", "adresse_numero", "adresse_nom_voie"]


def lire_dvf(chemins) -> pd.DataFrame:
    """Lit un ou plusieurs fichiers DVF géolocalisés (un par année)."""
    morceaux = []
    for i, chemin in enumerate(chemins):
        with open(chemin, "rb") as f:  # reconnu à son contenu : l'extension .gz se perd souvent au téléchargement
            compression = "gzip" if f.read(2) == b"\x1f\x8b" else None
        d = pd.read_csv(Path(chemin), usecols=COLONNES, low_memory=False, compression=compression,
                        dtype={"code_commune": str, "lot1_numero": str, "id_mutation": str})
        d["id_mutation"] = f"{i}-" + d["id_mutation"]  # numérotation propre à chaque fichier
        morceaux.append(d)
    return pd.concat(morceaux, ignore_index=True)


def une_ligne_par_vente(brut: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Garde les ventes classiques d'un seul logement, sans local professionnel. Renvoie aussi l'entonnoir de tri."""
    ventes = brut[brut["nature_mutation"] == "Vente"].copy()
    logements = ventes[ventes["type_local"].isin(["Maison", "Appartement"])].copy()

    # Un logement est répété pour chaque nature de terrain : cette clé évite de le compter plusieurs fois
    cle = ["id_parcelle", "lot1_numero", "surface_reelle_bati", "nombre_pieces_principales"]
    logements["cle_local"] = logements[cle].astype(object).fillna("-").astype(str).agg("|".join, axis=1)
    nb_logements = logements.groupby("id_mutation")["cle_local"].nunique()
    pro = ventes["type_local"].str.startswith("Local", na=False)
    avec_pro = set(ventes.loc[pro, "id_mutation"])
    avec_dependance = set(ventes.loc[ventes["type_local"] == "Dépendance", "id_mutation"])
    retenues = [m for m in nb_logements[nb_logements == 1].index if m not in avec_pro]

    terrain = (ventes[ventes["id_mutation"].isin(retenues)]
               .drop_duplicates(["id_mutation", "id_parcelle", "code_nature_culture", "surface_terrain"])
               .groupby("id_mutation")["surface_terrain"].sum(min_count=1))

    df = (logements[logements["id_mutation"].isin(retenues)]
          .drop_duplicates("id_mutation").set_index("id_mutation")
          .rename(columns={"valeur_fonciere": "prix", "surface_reelle_bati": "surface",
                           "nombre_pieces_principales": "pieces"}))
    df["surface_terrain"] = terrain.reindex(df.index).fillna(0)
    df["dependance"] = df.index.isin(avec_dependance).astype(int)
    df["date"] = pd.to_datetime(df["date_mutation"])
    entonnoir = {"mutations de type vente": int(ventes["id_mutation"].nunique()),
                 "ventes d'un seul logement": len(df)}

    df = df.dropna(subset=["prix", "surface", "longitude", "latitude"])
    entonnoir["avec prix et coordonnées"] = len(df)
    df["prix_m2"] = df["prix"] / df["surface"]
    df = df[df["surface"].between(SURFACE_MIN, SURFACE_MAX) & (df["prix"] >= PRIX_MIN)
            & df["prix_m2"].between(PRIX_M2_MIN, PRIX_M2_MAX)].copy()
    entonnoir["après retrait des valeurs aberrantes"] = len(df)

    df["pieces"] = df["pieces"].fillna(0)
    df["maison"] = (df["type_local"] == "Maison").astype(int)
    colonnes = ["date", "prix", "prix_m2", "code_commune", "nom_commune", "maison", "surface", "pieces",
                "surface_terrain", "dependance", "longitude", "latitude", "adresse_numero", "adresse_nom_voie"]
    return df[colonnes].sort_values("date"), entonnoir


def numero_mois(dates: pd.Series) -> np.ndarray:
    """Mois écoulés depuis janvier 2020 : permet au modèle de suivre le marché sur plusieurs années."""
    return ((dates.dt.year - 2020) * 12 + dates.dt.month).to_numpy()
