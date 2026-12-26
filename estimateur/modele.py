"""Modèle d'estimation : prix, fourchette calibrée, niveau de fiabilité.

Quatre versions sont entraînées, selon ce que l'utilisateur sait de son bien :
- « adresse » et « commune » : la V1. La seconde place le bien au centre de la commune, elle est donc moins précise ;
- « adresse_dpe » et « commune_dpe » : la V2, qui ajoute la classe énergie et l'année de construction.
La V1 reste utilisée quand le DPE est inconnu. Chaque version a sa propre erreur mesurée et sa propre fourchette.
Seules les versions « adresse » utilisent le prix des ventes voisines (voir voisinage.py) : au centre d'une commune, ce
repère n'apporte rien.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

from . import dpe, voisinage
from .donnees import SURFACE_MAX, SURFACE_MIN, numero_mois

SEED = 42
MODES = ("adresse", "commune", "adresse_dpe", "commune_dpe")   # la V1 d'abord : la V2 reprend ses seuils
_BASE = ["surface", "pieces", "surface_par_piece", "log_terrain", "dependance", "maison", "mois",
         "longitude", "latitude", "diagonale_1", "diagonale_2"]
VARIABLES = {"adresse": _BASE + voisinage.COLONNES, "commune": _BASE}
VARIABLES |= {f"{m}_dpe": v + dpe.COLONNES for m, v in list(VARIABLES.items())}
_RISQUE = ["ventes_commune", "dispersion_commune"]
NIVEAUX = ("elevee", "moyenne", "expert")
VENTES_MIN_AFFICHAGE = 10   # en dessous, aucun prix de commune n'est affiché
VENTES_MIN_FIABLE = 10      # en dessous, le dossier part toujours chez un expert
COUVERTURE_CIBLE = 0.80


def _gb(**options):
    # erreur absolue plutôt que quadratique : les ventes atypiques (cessions familiales, ruines) pèsent moins
    # sans arrêt anticipé : scikit-learn l'active seul au-delà de 10 000 lignes, ce qui changerait le modèle selon la taille
    reglages = {"loss": "absolute_error", "max_iter": 1200, "learning_rate": 0.03, "max_leaf_nodes": 31,
                "max_features": 0.5, "random_state": SEED, "early_stopping": False}
    return HistGradientBoostingRegressor(**{**reglages, **options})


def _gb_risque():
    return _gb(loss="squared_error", max_iter=200, learning_rate=0.05, min_samples_leaf=60)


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


def _adresse(mode):
    return mode.startswith("adresse")


def _avec_dpe(mode):
    return mode.endswith("_dpe")


def construire_variables(biens: pd.DataFrame, communes: pd.DataFrame, mode: str, voisins=None) -> pd.DataFrame:
    X = pd.DataFrame(index=biens.index)
    X["surface"] = biens["surface"].astype(float)
    X["pieces"] = biens["pieces"].astype(float)
    X["log_terrain"] = np.log1p(biens["surface_terrain"].astype(float))
    X["dependance"] = biens["dependance"].astype(float)
    X["maison"] = biens["maison"].astype(float)
    X["mois"] = biens["mois"].astype(float) if "mois" in biens else numero_mois(biens["date"]).astype(float)
    c = communes.reindex(biens["code_commune"])
    if _adresse(mode):
        X["longitude"], X["latitude"] = biens["longitude"].astype(float), biens["latitude"].astype(float)
    else:
        X["longitude"], X["latitude"] = c["longitude"].to_numpy(), c["latitude"].to_numpy()
    # frontières en diagonale : les arbres ne coupent sinon que nord-sud et est-ouest
    est, nord = (X["longitude"] - 2) * np.cos(np.radians(48.85)), X["latitude"] - 48.85
    X["diagonale_1"], X["diagonale_2"] = est + nord, est - nord
    X["surface_par_piece"] = X["surface"] / X["pieces"].clip(lower=1)
    if _adresse(mode):
        X[voisinage.COLONNES] = voisins
    if _avec_dpe(mode):  # valeur manquante quand le DPE est inconnu : le modèle sait la traiter
        X[dpe.COLONNES] = biens[dpe.COLONNES].astype(float)
    maison = biens["maison"].to_numpy() == 1
    for nom in ("ventes", "dispersion"):
        X[f"{nom}_commune"] = np.where(maison, c[f"{nom}_maison"], c[f"{nom}_appartement"])
    X["ventes_commune"] = X["ventes_commune"].fillna(0)
    return X


# ---------------------------------------------------------------- entraînement
def entrainer(ventes: pd.DataFrame, communes: pd.DataFrame, mode: str, mois_calibration: int, seuils=None) -> dict:
    """Entraîne prix, fourchette et risque. Les derniers mois servent à calibrer la fourchette.

    `seuils` : bornes de fiabilité de la V1, reprises par la V2 pour que « élevée » garde le même sens.
    """
    def variables(reference, biens, soi):
        voisins = voisinage.depuis_ventes(reference, biens, exclure_soi=soi) if _adresse(mode) else None
        return construire_variables(biens, communes, mode, voisins)

    V, VR = VARIABLES[mode], VARIABLES[mode] + _RISQUE
    X, y = variables(ventes, ventes, True), np.log(ventes["prix_m2"])
    prix = _gb().fit(X[V], y)

    # Fourchette : quantiles appris sur le début, marge mesurée sur les mois suivants (régression conformalisée)
    mois = numero_mois(ventes["date"])
    debut = mois <= mois.max() - mois_calibration
    fin = ~debut & (ventes["classe_energie"].notna().to_numpy() if _avec_dpe(mode) else True)
    passe, calib = ventes[debut], ventes[fin]
    Xp, Xc, yc = variables(passe, passe, True), variables(passe, calib, False), y[fin]
    bas = _gb(loss="quantile", quantile=0.10).fit(Xp[V], y[debut])
    haut = _gb(loss="quantile", quantile=0.90).fit(Xp[V], y[debut])
    depassement = np.maximum(bas.predict(Xc[V]) - yc, yc - haut.predict(Xc[V]))
    marge = float(np.quantile(depassement, min(1.0, COUVERTURE_CIBLE * (1 + 1 / len(yc)))))

    # Fiabilité : un second modèle apprend l'erreur du premier sur des ventes qu'il n'avait pas vues
    plis = KFold(5, shuffle=True, random_state=SEED)
    erreur = np.abs(cross_val_predict(_gb(), X[V], y, cv=plis) - y)
    risque = _gb_risque().fit(X[VR], erreur)
    if seuils is None:
        risque_hors_pli = cross_val_predict(_gb_risque(), X[VR], erreur, cv=plis)
        seuils = [float(q) for q in np.quantile(risque_hors_pli, [0.50, 0.80])]
    return {"prix": prix, "bas": bas, "haut": haut, "marge": marge, "risque": risque, "seuils": seuils}


def entrainer_tout(ventes: pd.DataFrame, communes: pd.DataFrame, mois_calibration: int) -> dict:
    modeles = {}
    for mode in MODES:
        base = modeles.get(mode.removesuffix("_dpe"))
        modeles[mode] = entrainer(ventes, communes, mode, mois_calibration, base["seuils"] if base else None)
    return modeles


def predire(modele: dict, communes: pd.DataFrame, biens: pd.DataFrame, mode: str, voisins=None) -> pd.DataFrame:
    X, V = construire_variables(biens, communes, mode, voisins), VARIABLES[mode]
    s = X["surface"].to_numpy()
    r = pd.DataFrame(index=biens.index)
    r["prix"] = np.exp(modele["prix"].predict(X[V])) * s
    bas = np.exp(modele["bas"].predict(X[V]) - modele["marge"]) * s
    haut = np.exp(modele["haut"].predict(X[V]) + modele["marge"]) * s
    r["bas"], r["haut"] = np.minimum(bas, r["prix"]), np.maximum(haut, r["prix"])
    score = modele["risque"].predict(X[V + _RISQUE])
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

    def erreurs(estime, qui):
        e = np.abs(estime - test["prix"])[qui] / test["prix"][qui]
        return e, {"ventes": int(qui.sum()), "erreur_mediane": float(e.median()), "a_10pct": float((e <= .10).mean()),
                   "a_20pct": float((e <= .20).mean())}

    pm2 = passe.groupby(["code_commune", "maison"])["prix_m2"].median()
    par_type = passe.groupby("maison")["prix_m2"].median()
    reference = np.array([pm2.get((c, m), par_type[m]) for c, m in zip(test["code_commune"], test["maison"])])
    toutes, avec_dpe = pd.Series(True, index=test.index), test["classe_energie"].notna()
    bilan = {"ventes_apprentissage": len(passe), "ventes_test": len(test), "ventes_test_dpe": int(avec_dpe.sum()),
             "test_du": str(test["date"].min().date()), "test_au": str(test["date"].max().date()),
             "reference_mediane_commune": erreurs(reference * test["surface"], toutes)[1], "modes": {}}

    voisins, estimes = voisinage.depuis_ventes(passe, test), {}
    for mode, modele in entrainer_tout(passe, communes, mois_calibration).items():
        p = estimes[mode] = predire(modele, communes, test, mode, voisins if _adresse(mode) else None)
        qui = avec_dpe if _avec_dpe(mode) else toutes
        e, mesures = erreurs(p["prix"], qui)
        p, t = p[qui], test[qui]
        mesures["couverture"] = float(t["prix"].between(p["bas"], p["haut"]).mean())
        mesures["largeur_mediane"] = float(((p["haut"] - p["bas"]) / p["prix"]).median())
        mesures["par_type"] = {n: float(e[t["maison"] == m].median()) for m, n in ((0, "appartement"), (1, "maison"))}
        mesures["par_niveau"] = {n: {"part": float((p["fiabilite"] == n).mean()),
                                     "erreur_mediane": float(e[p["fiabilite"] == n].median())
                                     if (p["fiabilite"] == n).any() else None} for n in NIVEAUX}
        if _avec_dpe(mode):  # comparaison juste : la V1 sur exactement les mêmes ventes
            v1 = estimes[mode.removesuffix("_dpe")]
            mesures["v1_memes_ventes"] = erreurs(v1["prix"], qui)[1]
            mesures["v1_memes_ventes"]["largeur_mediane"] = float(((v1["haut"] - v1["bas"]) / v1["prix"])[qui].median())
            mesures["v1_memes_ventes"]["part_elevee"] = float((v1["fiabilite"][qui] == "elevee").mean())
            mesures["v1_memes_ventes"]["part_expert"] = float((v1["fiabilite"][qui] == "expert").mean())
        bilan["modes"][mode] = mesures
    return bilan


# ---------------------------------------------------------------- estimation d'un bien
def estimer(paquet: dict, *, code_commune: str, maison: bool, surface: float, pieces: int,
            terrain: float = 0, dependance: bool = False, longitude=None, latitude=None,
            classe_energie: str | None = None, annee_construction: int | None = None) -> dict:
    """Estime un bien. Sans coordonnées, version « commune » ; avec le DPE ou l'année, V2 et rappel du prix de la V1."""
    communes = paquet["communes"]
    if code_commune not in communes.index:
        raise ValueError("Commune absente des données.")
    if not SURFACE_MIN <= surface <= SURFACE_MAX:
        raise ValueError(f"La surface doit être comprise entre {SURFACE_MIN} et {SURFACE_MAX} m².")
    if classe_energie is not None and classe_energie not in dpe.CLASSES:
        raise ValueError("La classe énergie va de A à G.")
    v1 = mode = "adresse" if longitude is not None and latitude is not None else "commune"
    if classe_energie or annee_construction:
        mode += "_dpe"
    bien = pd.DataFrame([{"code_commune": code_commune, "maison": int(maison), "surface": surface, "pieces": pieces,
                          "surface_terrain": terrain if maison else 0, "dependance": int(dependance),
                          "longitude": longitude, "latitude": latitude, "mois": paquet["infos"]["dernier_mois"],
                          "classe_energie": dpe.CLASSES.index(classe_energie) + 1 if classe_energie else np.nan,
                          "annee_construction": max(annee_construction, dpe.ANNEE_MIN) if annee_construction
                          else np.nan}])
    voisins = voisinage.depuis_carte(paquet["carte"], bien) if v1 == "adresse" else None
    r = predire(paquet["modeles"][mode], communes, bien, mode, voisins).iloc[0]
    prix_v1 = float(r["prix"]) if mode == v1 else float(
        predire(paquet["modeles"][v1], communes, bien, v1, voisins)["prix"].iloc[0])
    suffixe = "maison" if maison else "appartement"
    repere = communes.loc[code_commune, f"prix_m2_{suffixe}"]
    return {"prix": float(r["prix"]), "bas": float(r["bas"]), "haut": float(r["haut"]),
            "prix_m2": float(r["prix"] / surface), "fiabilite": r["fiabilite"], "mode": mode, "prix_v1": prix_v1,
            "ventes_commune": int(communes.loc[code_commune, f"ventes_{suffixe}"]),
            "prix_m2_commune": None if pd.isna(repere) else float(repere)}
