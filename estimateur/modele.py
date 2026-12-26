"""Modèle d'estimation : prix, fourchette calibrée, niveau de fiabilité.

Deux versions sont entraînées, car l'utilisateur ne donne pas toujours son adresse :
- « adresse » : coordonnées GPS du bien ;
- « commune » : coordonnées du centre de la commune, donc moins précise.
Chacune a sa propre erreur mesurée et sa propre fourchette.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

from .donnees import SURFACE_MAX, SURFACE_MIN, numero_mois

SEED = 42
VARIABLES = ["surface", "pieces", "log_terrain", "dependance", "maison", "mois", "longitude", "latitude"]
VARIABLES_RISQUE = VARIABLES + ["ventes_commune", "dispersion_commune"]
MODES = ("adresse", "commune")
NIVEAUX = ("elevee", "moyenne", "expert")
VENTES_MIN_AFFICHAGE = 10   # en dessous, aucun prix de commune n'est affiché
VENTES_MIN_FIABLE = 10      # en dessous, le dossier part toujours chez un expert
COUVERTURE_CIBLE = 0.80


def _gb(iterations=800, **options):
    # sans arrêt anticipé : scikit-learn l'active seul au-delà de 10 000 lignes, ce qui changerait le modèle selon la taille
    return HistGradientBoostingRegressor(max_iter=iterations, learning_rate=0.05, random_state=SEED,
                                         early_stopping=False, **options)


# ---------------------------------------------------------------- table des communes
def table_communes(ventes: pd.DataFrame) -> pd.DataFrame:
    """Agrégats par commune. Aucune vente individuelle ne doit pouvoir être retrouvée ici."""
    recentes = ventes[ventes["date"] > ventes["date"].max() - pd.DateOffset(months=12)]
    lignes = []
    for code, g in ventes.groupby("code_commune"):
        ligne = {"code_commune": code, "nom_commune": g["nom_commune"].mode().iloc[0]}
        # centre arrondi : au kilomètre près quand il y a peu de ventes, à 100 m près sinon
        decimales = 2 if len(g) < VENTES_MIN_AFFICHAGE else 3
        ligne["longitude"] = round(g["longitude"].median(), decimales)
        ligne["latitude"] = round(g["latitude"].median(), decimales)
        for maison, suffixe in ((0, "appartement"), (1, "maison")):
            t, r = g[g["maison"] == maison], recentes[(recentes["code_commune"] == code)
                                                      & (recentes["maison"] == maison)]
            log_pm2 = np.log(t["prix_m2"])
            assez = len(t) >= VENTES_MIN_AFFICHAGE
            ligne[f"ventes_{suffixe}"] = len(t)
            ligne[f"dispersion_{suffixe}"] = (log_pm2.quantile(.75) - log_pm2.quantile(.25)) if assez else np.nan
            ligne[f"prix_m2_{suffixe}"] = (round(r["prix_m2"].median(), -1) if len(r) >= VENTES_MIN_AFFICHAGE
                                           else np.nan)
        lignes.append(ligne)
    return pd.DataFrame(lignes).set_index("code_commune").sort_values("nom_commune")


def construire_variables(biens: pd.DataFrame, communes: pd.DataFrame, mode: str) -> pd.DataFrame:
    X = pd.DataFrame(index=biens.index)
    X["surface"] = biens["surface"].astype(float)
    X["pieces"] = biens["pieces"].astype(float)
    X["log_terrain"] = np.log1p(biens["surface_terrain"].astype(float))
    X["dependance"] = biens["dependance"].astype(float)
    X["maison"] = biens["maison"].astype(float)
    X["mois"] = biens["mois"].astype(float) if "mois" in biens else numero_mois(biens["date"]).astype(float)
    c = communes.reindex(biens["code_commune"])
    if mode == "adresse":
        X["longitude"], X["latitude"] = biens["longitude"].astype(float), biens["latitude"].astype(float)
    else:
        X["longitude"], X["latitude"] = c["longitude"].to_numpy(), c["latitude"].to_numpy()
    maison = biens["maison"].to_numpy() == 1
    for nom in ("ventes", "dispersion"):
        X[f"{nom}_commune"] = np.where(maison, c[f"{nom}_maison"], c[f"{nom}_appartement"])
    X["ventes_commune"] = X["ventes_commune"].fillna(0)
    return X


# ---------------------------------------------------------------- entraînement
def entrainer(ventes: pd.DataFrame, communes: pd.DataFrame, mode: str, mois_calibration: int) -> dict:
    """Entraîne prix, fourchette et risque. Les derniers mois servent à calibrer la fourchette."""
    X, y = construire_variables(ventes, communes, mode), np.log(ventes["prix_m2"])
    prix = _gb().fit(X[VARIABLES], y)

    # Fourchette : quantiles appris sur le début, marge mesurée sur les mois suivants (régression conformalisée)
    mois = X["mois"]
    debut = mois <= mois.max() - mois_calibration
    bas = _gb(loss="quantile", quantile=0.10).fit(X.loc[debut, VARIABLES], y[debut])
    haut = _gb(loss="quantile", quantile=0.90).fit(X.loc[debut, VARIABLES], y[debut])
    Xc, yc = X.loc[~debut, VARIABLES], y[~debut]
    depassement = np.maximum(bas.predict(Xc) - yc, yc - haut.predict(Xc))
    marge = float(np.quantile(depassement, min(1.0, COUVERTURE_CIBLE * (1 + 1 / len(yc)))))

    # Fiabilité : un second modèle apprend l'erreur du premier sur des ventes qu'il n'avait pas vues
    plis = KFold(5, shuffle=True, random_state=SEED)
    erreur = np.abs(cross_val_predict(_gb(), X[VARIABLES], y, cv=plis) - y)
    risque = _gb(200, min_samples_leaf=60).fit(X[VARIABLES_RISQUE], erreur)
    risque_hors_pli = cross_val_predict(_gb(200, min_samples_leaf=60), X[VARIABLES_RISQUE], erreur, cv=plis)
    seuils = [float(s) for s in np.quantile(risque_hors_pli, [0.50, 0.80])]
    return {"prix": prix, "bas": bas, "haut": haut, "marge": marge, "risque": risque, "seuils": seuils}


def predire(modele: dict, communes: pd.DataFrame, biens: pd.DataFrame, mode: str) -> pd.DataFrame:
    X = construire_variables(biens, communes, mode)
    s = X["surface"].to_numpy()
    r = pd.DataFrame(index=biens.index)
    r["prix"] = np.exp(modele["prix"].predict(X[VARIABLES])) * s
    bas = np.exp(modele["bas"].predict(X[VARIABLES]) - modele["marge"]) * s
    haut = np.exp(modele["haut"].predict(X[VARIABLES]) + modele["marge"]) * s
    r["bas"], r["haut"] = np.minimum(bas, r["prix"]), np.maximum(haut, r["prix"])
    score = modele["risque"].predict(X[VARIABLES_RISQUE])
    r["fiabilite"] = np.select([score <= modele["seuils"][0], score <= modele["seuils"][1]],
                               ["elevee", "moyenne"], "expert")
    r.loc[X["ventes_commune"].to_numpy() < VENTES_MIN_FIABLE, "fiabilite"] = "expert"
    return r


# ---------------------------------------------------------------- évaluation
def evaluer(ventes: pd.DataFrame, mois_test: int = 3, mois_calibration: int = 2) -> dict:
    """Apprend sur le passé, teste sur les derniers mois. La table des communes ne voit pas le test."""
    mois = pd.Series(numero_mois(ventes["date"]), index=ventes.index)
    est_test = mois > mois.max() - mois_test
    passe, test = ventes[~est_test], ventes[est_test]
    communes = table_communes(passe)
    connues = test["code_commune"].isin(communes.index)
    test = test[connues]

    def erreurs(estime):
        e = np.abs(estime - test["prix"]) / test["prix"]
        return e, {"erreur_mediane": float(e.median()), "a_10pct": float((e <= .10).mean()),
                   "a_20pct": float((e <= .20).mean())}

    pm2 = passe.groupby(["code_commune", "maison"])["prix_m2"].median()
    par_type = passe.groupby("maison")["prix_m2"].median()
    reference = np.array([pm2.get((c, m), par_type[m]) for c, m in zip(test["code_commune"], test["maison"])])
    bilan = {"ventes_apprentissage": len(passe), "ventes_test": len(test),
             "test_du": str(test["date"].min().date()), "test_au": str(test["date"].max().date()),
             "reference_mediane_commune": erreurs(reference * test["surface"])[1], "modes": {}}

    for mode in MODES:
        p = predire(entrainer(passe, communes, mode, mois_calibration), communes, test, mode)
        e, mesures = erreurs(p["prix"])
        mesures["couverture"] = float(test["prix"].between(p["bas"], p["haut"]).mean())
        mesures["largeur_mediane"] = float(((p["haut"] - p["bas"]) / p["prix"]).median())
        mesures["par_type"] = {n: float(e[test["maison"] == m].median()) for m, n in ((0, "appartement"), (1, "maison"))}
        mesures["par_niveau"] = {n: {"part": float((p["fiabilite"] == n).mean()),
                                     "erreur_mediane": float(e[p["fiabilite"] == n].median())
                                     if (p["fiabilite"] == n).any() else None} for n in NIVEAUX}
        bilan["modes"][mode] = mesures
    return bilan


# ---------------------------------------------------------------- estimation d'un bien
def estimer(paquet: dict, *, code_commune: str, maison: bool, surface: float, pieces: int,
            terrain: float = 0, dependance: bool = False, longitude=None, latitude=None) -> dict:
    """Estime un bien. Sans coordonnées, bascule sur le modèle « commune »."""
    communes = paquet["communes"]
    if code_commune not in communes.index:
        raise ValueError("Commune absente des données.")
    if not SURFACE_MIN <= surface <= SURFACE_MAX:
        raise ValueError(f"La surface doit être comprise entre {SURFACE_MIN} et {SURFACE_MAX} m².")
    mode = "adresse" if longitude is not None and latitude is not None else "commune"
    bien = pd.DataFrame([{"code_commune": code_commune, "maison": int(maison), "surface": surface, "pieces": pieces,
                          "surface_terrain": terrain if maison else 0, "dependance": int(dependance),
                          "longitude": longitude, "latitude": latitude, "mois": paquet["infos"]["dernier_mois"]}])
    r = predire(paquet["modeles"][mode], communes, bien, mode).iloc[0]
    suffixe = "maison" if maison else "appartement"
    repere = communes.loc[code_commune, f"prix_m2_{suffixe}"]
    return {"prix": float(r["prix"]), "bas": float(r["bas"]), "haut": float(r["haut"]),
            "prix_m2": float(r["prix"] / surface), "fiabilite": r["fiabilite"], "mode": mode,
            "ventes_commune": int(communes.loc[code_commune, f"ventes_{suffixe}"]),
            "prix_m2_commune": None if pd.isna(repere) else float(repere)}
