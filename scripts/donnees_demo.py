"""Fabrique un faux fichier au format DVF, pour développer et tester sans les vraies données.

Les prix sont INVENTÉS par une formule : aucun chiffre issu de ce fichier ne doit être cité.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# code INSEE, nom, longitude, latitude (approximatives)
COMMUNES = [("78646", "Versailles", 2.13, 48.80), ("78498", "Poissy", 2.04, 48.93),
            ("78551", "Saint-Germain-en-Laye", 2.09, 48.90), ("78361", "Mantes-la-Jolie", 1.71, 48.99),
            ("78517", "Rambouillet", 1.83, 48.64), ("78586", "Sartrouville", 2.16, 48.94),
            ("78297", "Guyancourt", 2.07, 48.77), ("78440", "Les Mureaux", 1.91, 48.99),
            ("78172", "Conflans-Sainte-Honorine", 2.10, 49.00), ("78310", "Houdan", 1.60, 48.79)]


def fabriquer(n=5000, graine=0) -> pd.DataFrame:
    rng = np.random.default_rng(graine)
    poids = np.array([16, 14, 12, 12, 10, 14, 10, 8, 14, 0.12]); poids /= poids.sum()
    lignes = []
    for i in range(n):
        code, nom, lon, lat = COMMUNES[rng.choice(len(COMMUNES), p=poids)]
        maison = rng.random() < 0.45
        surface = float(np.clip(rng.lognormal(np.log(100 if maison else 60), 0.35), 12, 350).round())
        lon, lat = lon + rng.normal(0, .012), lat + rng.normal(0, .008)
        pm2 = 2200 + 9000 * max(0, lon - 1.6) + 600 * np.sin(lon * 300) - 3 * (surface - 60)
        prix = round(max(pm2, 1300) * surface * rng.lognormal(0, 0.16), -2)
        base = dict(id_mutation=f"2024-{i}", nature_mutation="Vente", valeur_fonciere=prix, code_commune=code,
                    date_mutation=str((pd.Timestamp("2024-01-02") + pd.Timedelta(days=int(rng.integers(0, 364)))).date()),
                    nom_commune=nom, adresse_numero=1 + i % 80, adresse_nom_voie="RUE FICTIVE", id_parcelle=f"{code}000AB{i:04d}", longitude=lon, latitude=lat)
        logement = dict(base, type_local="Maison" if maison else "Appartement", surface_reelle_bati=surface,
                        lot1_numero=None if maison else str(i % 90 + 1), nombre_pieces_principales=max(1, round(surface / 22)),
                        code_nature_culture="S" if maison else None,
                        surface_terrain=float(rng.integers(150, 900)) if maison else None)
        lignes.append(logement)
        if maison and rng.random() < .3:    # même maison répétée pour une parcelle de jardin
            lignes.append(dict(logement, code_nature_culture="J", surface_terrain=200.0))
        if rng.random() < .4:
            lignes.append(dict(base, type_local="Dépendance"))
        if rng.random() < .03:              # vente mixte, à écarter
            lignes.append(dict(base, type_local="Local industriel. commercial ou assimilé", surface_reelle_bati=80.0))
    return pd.DataFrame(lignes)


def dpe_fictifs(ventes, graine=0) -> np.ndarray:
    """Classe énergie et année inventées, connues pour six ventes sur dix."""
    rng = np.random.default_rng(graine)
    v = np.c_[rng.integers(1, 8, len(ventes)), rng.integers(1900, 2024, len(ventes))].astype(float)
    v[rng.random(len(ventes)) > .6] = np.nan
    return v


if __name__ == "__main__":
    dossier = Path(__file__).resolve().parent.parent / "data" / "demo"
    dossier.mkdir(parents=True, exist_ok=True)
    fabriquer().to_csv(dossier / "78_demo.csv.gz", index=False)
    print("Données fictives écrites dans", dossier)
