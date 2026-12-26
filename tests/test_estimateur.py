import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RACINE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(RACINE), str(RACINE / "scripts")]
from donnees_demo import dpe_fictifs, fabriquer  # noqa: E402
from estimateur import geocodage, usage, voisinage  # noqa: E402
from estimateur.donnees import lire_dvf, une_ligne_par_vente  # noqa: E402
from estimateur.dpe import COLONNES, mots, rapprocher  # noqa: E402
from estimateur.modele import entrainer_tout, estimer, evaluer, table_communes  # noqa: E402
from estimateur.donnees import numero_mois  # noqa: E402


@pytest.fixture(scope="session")
def ventes():
    v = une_ligne_par_vente(fabriquer(1500, graine=1))[0]
    v[COLONNES] = dpe_fictifs(v)
    return v


@pytest.fixture(scope="session")
def paquet(ventes):
    communes = table_communes(ventes)
    return {"communes": communes, "carte": voisinage.construire_carte(ventes), "modeles": entrainer_tout(ventes, communes, 3),
            "infos": {"dernier_mois": int(numero_mois(ventes["date"]).max())}}


def _lignes(*lignes):
    base = dict(id_mutation="a", date_mutation="2024-03-01", nature_mutation="Vente", valeur_fonciere=300000.0,
                code_commune="78498", nom_commune="Poissy", id_parcelle="P1", lot1_numero=None, type_local="Maison",
                surface_reelle_bati=100.0, nombre_pieces_principales=5, code_nature_culture="S",
                surface_terrain=300.0, longitude=2.04, latitude=48.93, adresse_numero=12, adresse_nom_voie="AV DU GENERAL DE GAULLE")
    return pd.DataFrame([{**base, **l} for l in lignes])


def test_maison_repetee_comptee_une_fois_et_terrain_somme():
    df, _ = une_ligne_par_vente(_lignes({}, {"code_nature_culture": "J", "surface_terrain": 200.0}))
    assert len(df) == 1 and df["surface_terrain"].iloc[0] == 500


def test_ventes_ecartees():
    df, _ = une_ligne_par_vente(_lignes(
        {"id_mutation": "deux"}, {"id_mutation": "deux", "id_parcelle": "P2"},
        {"id_mutation": "pro"}, {"id_mutation": "pro", "type_local": "Local industriel. commercial ou assimilé"},
        {"id_mutation": "neuf", "nature_mutation": "Vente en l'état futur d'achèvement"},
        {"id_mutation": "euro", "valeur_fonciere": 1.0}, {"id_mutation": "gps", "longitude": np.nan},
        {"id_mutation": "ok"}))
    assert list(df.index) == ["ok"]


def test_fichier_compresse_sans_extension_gz(tmp_path):
    d = _lignes({})
    d.to_csv(tmp_path / "a.csv", index=False, compression="gzip")
    d.to_csv(tmp_path / "b.csv", index=False)
    lu = lire_dvf([tmp_path / "a.csv", tmp_path / "b.csv"])
    assert lu["id_mutation"].nunique() == 2  # deux années peuvent réutiliser le même identifiant


def test_dependance_detectee():
    df, _ = une_ligne_par_vente(_lignes({}, {"type_local": "Dépendance", "surface_reelle_bati": np.nan}))
    assert df["dependance"].iloc[0] == 1


def test_petite_commune_masquee(ventes):
    peu = ventes[ventes["code_commune"] == "78498"].head(3)
    c = table_communes(peu).iloc[0]
    assert np.isnan(c["prix_m2_maison"]) and np.isnan(c["prix_m2_appartement"])
    assert c["longitude"] == round(c["longitude"], 2)


@pytest.mark.parametrize("gps", [{}, {"longitude": 2.04, "latitude": 48.93}])
def test_estimation_coherente(paquet, gps):
    r = estimer(paquet, code_commune="78498", maison=False, surface=60, pieces=3, **gps)
    assert r["bas"] <= r["prix"] <= r["haut"]
    assert r["mode"] == ("adresse" if gps else "commune")
    assert r["prix_m2"] == pytest.approx(r["prix"] / 60)


def test_v1_conservee_quand_le_dpe_est_inconnu(paquet):
    bien = dict(code_commune="78498", maison=False, surface=60, pieces=3, longitude=2.04, latitude=48.93)
    sans, avec = estimer(paquet, **bien), estimer(paquet, **bien, classe_energie="C", annee_construction=1990)
    assert sans["mode"] == "adresse" and sans["prix"] == sans["prix_v1"]
    assert avec["mode"] == "adresse_dpe" and avec["prix_v1"] == sans["prix"]
    assert estimer(paquet, **bien, annee_construction=1990)["mode"] == "adresse_dpe"
    with pytest.raises(ValueError):
        estimer(paquet, **bien, classe_energie="H")


def test_rapprochement_dpe():
    vente = une_ligne_par_vente(_lignes({}))[0]     # maison de 100 m², vendue le 1er mars 2024
    base = dict(date=pd.Timestamp("2024-01-10"), maison=1, code_commune="78498", surface=101.0, latitude=48.9301,
                longitude=2.0401, numero=12.0, mots=mots("Avenue du Général de Gaulle"), classe_energie=4.0,
                annee_construction=1970.0)
    trouve = lambda **k: rapprocher(vente, pd.DataFrame([{**base, **k}])).iloc[0]
    assert trouve()["classe_energie"] == 4
    assert np.isnan(trouve(date=pd.Timestamp("2024-09-01"))["classe_energie"])   # après la vente : fuite d'information
    assert np.isnan(trouve(surface=140.0)["classe_energie"])                     # un autre logement de l'immeuble...
    assert trouve(surface=140.0)["annee_construction"] == 1970                   # ...mais la même année
    assert np.isnan(trouve(numero=14.0)["annee_construction"])                   # le voisin ne compte pas


def test_peu_de_ventes_envoie_chez_un_expert(paquet):
    p = {**paquet, "communes": paquet["communes"].assign(ventes_maison=2)}
    assert estimer(p, code_commune="78498", maison=True, surface=100, pieces=5)["fiabilite"] == "expert"


@pytest.mark.parametrize("champs", [{"code_commune": "75056", "surface": 60}, {"code_commune": "78498", "surface": 5}])
def test_saisies_refusees(paquet, champs):
    with pytest.raises(ValueError):
        estimer(paquet, maison=False, pieces=2, **champs)


def test_carte_identique_au_calcul_direct(ventes):
    direct = voisinage.depuis_ventes(ventes, ventes)
    carte = voisinage.depuis_carte(voisinage.construire_carte(ventes), ventes)
    np.testing.assert_allclose(carte, direct, atol=1e-5)


def test_une_vente_ne_voit_pas_son_propre_prix(ventes):
    truquee = ventes.copy()
    qui = truquee.index[0]
    truquee.loc[qui, "prix_m2"] = 1e9
    a = voisinage.depuis_ventes(ventes, ventes.loc[[qui]], exclure_soi=True)
    b = voisinage.depuis_ventes(truquee, truquee.loc[[qui]], exclure_soi=True)
    np.testing.assert_allclose(a, b)


def test_evaluation_sur_le_futur(ventes):
    b = evaluer(ventes)
    assert b["test_du"] >= "2024-10-01"
    assert 0.6 < b["modes"]["adresse"]["couverture"] < 0.97
    v2 = b["modes"]["adresse_dpe"]
    assert v2["ventes"] == v2["v1_memes_ventes"]["ventes"] == b["ventes_test_dpe"] < b["ventes_test"]


class _Rep:
    def __init__(self, corps): self.corps = corps
    def raise_for_status(self): pass
    def json(self): return self.corps


def test_geocodage_filtre(monkeypatch):
    def f(type_, code): return {"geometry": {"coordinates": [2.0, 48.9]},
                                "properties": {"type": type_, "citycode": code, "label": type_}}
    monkeypatch.setattr(geocodage.requests, "get", lambda *a, **k: _Rep(
        {"features": [f("municipality", "78498"), f("street", "78646"), f("housenumber", "78498")]}))
    assert [x["libelle"] for x in geocodage.chercher_adresse("12 rue X", "78498")] == ["housenumber"]


def test_geocodage_en_panne(monkeypatch):
    def panne(*a, **k): raise geocodage.requests.ConnectionError
    monkeypatch.setattr(geocodage.requests, "get", panne)
    with pytest.raises(geocodage.GeocodageIndisponible):
        geocodage.chercher_adresse("12 rue X", "78498")


def test_compteur(tmp_path):
    f = tmp_path / "u.db"
    for s in ("a", "a", "b"):
        usage.enregistrer(s, "maison", "commune", "moyenne", f)
    assert usage.bilan(f) == {"estimations": 3, "sessions": 2}
