"""Estimateur immobilier des Yvelines. Lancer avec : streamlit run app.py"""
import sys
import uuid
from datetime import date
from pathlib import Path

import joblib
import streamlit as st

RACINE = Path(__file__).parent
# L'hébergeur garde les modules en mémoire quand le dépôt est mis à jour : on les recharge dès que leur code change,
# sinon la nouvelle interface appelle l'ancien modèle.
empreinte = max(f.stat().st_mtime_ns for f in (RACINE / "estimateur").glob("*.py"))
if getattr(sys, "_estimateur_empreinte", None) != empreinte:
    for nom in [n for n in sys.modules if n.split(".")[0] == "estimateur"]:
        del sys.modules[nom]
    sys._estimateur_empreinte = empreinte

from estimateur import usage  # noqa: E402
from estimateur.donnees import SURFACE_MAX, SURFACE_MIN  # noqa: E402
from estimateur.dpe import CLASSES  # noqa: E402
from estimateur.geocodage import GeocodageIndisponible, chercher_adresse  # noqa: E402
from estimateur.modele import estimer  # noqa: E402

MODELE = RACINE / "modele" / "estimateur.joblib"
if not MODELE.exists():  # pas encore de vrai modèle : version de démonstration, signalée par un bandeau rouge
    MODELE = RACINE / "modele_demo" / "estimateur.joblib"
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
        "novembre", "décembre"]
NIVEAUX = {
    "elevee": ("Fiabilité élevée", "#0B6E5F", "Ce type de bien fait partie de ceux que le modèle estime le mieux."),
    "moyenne": ("Fiabilité moyenne", "#A85B00", "Prenez la fourchette comme repère plutôt que le prix seul."),
    "expert": ("À faire vérifier par un expert", "#B3261E",
               "Les ventes comparables sont trop rares ou trop différentes entre elles : demandez une expertise avant toute décision."),
}

st.set_page_config(page_title="Estimateur immobilier des Yvelines", page_icon="🏠", layout="centered")
st.markdown("""<style>
.block-container{padding-top:2.6rem;max-width:760px}
.carte{border:1px solid #D5E3E0;border-radius:14px;padding:1.2rem 1.3rem;margin:.4rem 0 1rem}
.prix{font-size:2.6rem;font-weight:700;line-height:1.1;color:#14213D}
.sous{color:#4A5568;font-size:.95rem}
.badge{display:inline-block;color:#fff;border-radius:99px;padding:.25rem .8rem;font-weight:600;font-size:.9rem;margin:.9rem 0 .3rem}
.piste{position:relative;height:10px;border-radius:99px;background:#BFE0D9;margin:1.3rem 0 .5rem}
.repere{position:absolute;top:-5px;width:4px;height:20px;border-radius:2px;background:#14213D;transform:translateX(-2px)}
.bornes{display:flex;justify-content:space-between;font-weight:600}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def charger(chemin, modifie_le):
    return joblib.load(chemin)


def euros(x, pas=1000):
    return f"{round(x / pas) * pas:,.0f}".replace(",", "\u202f") + "\u00a0€"


def pct(x):
    return f"{100 * x:.1f}".replace(".", ",") + "\u00a0%"


def jour(iso):
    d = date.fromisoformat(iso)
    return f"{MOIS[d.month - 1]} {d.year}"


def depuis(iso):
    return ("d'" if jour(iso)[0] in "ao" else "de ") + jour(iso)


if not MODELE.exists():
    st.error("Le modèle n'est pas encore entraîné. Lancez `python scripts/entrainer.py`, puis rechargez la page.")
    st.stop()

paquet = charger(str(MODELE), MODELE.stat().st_mtime)
communes, infos = paquet["communes"], paquet["infos"]
st.session_state.setdefault("session", uuid.uuid4().hex)

st.title("Combien vaut ce logement ?")
st.write("Un prix, une fourchette, et surtout un avis sur la confiance à leur accorder. Yvelines (78).")
if infos["demo"]:
    st.error("**Version de démonstration.** Le modèle a été entraîné sur des données inventées : "
             "les prix affichés n'ont aucune valeur.")

onglet_estimer, onglet_methode = st.tabs(["Estimer", "Comment ça marche"])

with onglet_estimer:
    code = st.selectbox("Commune", communes.index, index=None, placeholder="Choisissez ou tapez une commune",
                        format_func=lambda c: communes.loc[c, "nom_commune"])
    adresse = st.text_input("Adresse (facultatif)", placeholder="12 rue de la Gare",
                            help="Elle rend l'estimation plus précise. Elle est envoyée au service public de "
                                 "géocodage de l'IGN et n'est pas conservée par cette application.")
    type_bien = st.radio("Type de bien", ["Appartement", "Maison"], horizontal=True)
    maison = type_bien == "Maison"
    g, d = st.columns(2)
    surface = g.number_input("Surface habitable (m²)", SURFACE_MIN, SURFACE_MAX, 100 if maison else 60, key=f"s{maison}")
    pieces = d.number_input("Nombre de pièces", 1, 15, 5 if maison else 3, key=f"p{maison}",
                            help="Pièces principales : séjour et chambres, sans cuisine ni salle de bains.")
    terrain = st.number_input("Surface du terrain (m²)", 0, 20000, 300, step=50) if maison else 0
    dependance = st.checkbox("Avec garage, cave, parking ou autre dépendance")

    st.markdown("**Diagnostic énergétique (facultatif, estimation plus précise)**")
    g, d = st.columns(2)
    classe = g.selectbox("Classe énergie (DPE)", list(CLASSES), index=None, placeholder="Je ne sais pas",
                         help="La lettre de A à G, obligatoire sur toutes les annonces de vente.")
    annee = d.number_input("Année de construction", 1600, date.today().year, None, placeholder="Je ne sais pas",
                           help="Même approximative. Elle figure sur le diagnostic.")

    if st.button("Estimer le prix", type="primary", width="stretch"):
        st.session_state.pop("resultat", None)
        if code is None:
            st.warning("Choisissez d'abord une commune.")
        else:
            lieu, note = None, None
            if adresse.strip():
                try:
                    trouvees = chercher_adresse(adresse, code)
                    lieu = trouvees[0] if trouvees else None
                    if lieu is None:
                        note = "Adresse introuvable dans cette commune : l'estimation porte sur la commune entière."
                except GeocodageIndisponible:
                    note = "Le service d'adresses ne répond pas : l'estimation porte sur la commune entière."
            r = estimer(paquet, code_commune=code, maison=maison, surface=surface, pieces=pieces, terrain=terrain,
                        dependance=dependance, longitude=lieu and lieu["longitude"], latitude=lieu and lieu["latitude"],
                        classe_energie=classe, annee_construction=annee)
            try:
                usage.enregistrer(st.session_state["session"], type_bien.lower(), r["mode"], r["fiabilite"])
            except Exception:  # le compteur ne doit jamais bloquer une estimation
                pass
            st.session_state["resultat"] = {
                **r, "note": note, "lieu": lieu["libelle"] if lieu else communes.loc[code, "nom_commune"],
                "bien": f"{type_bien} de {surface} m², {pieces} pièce{'s' if pieces > 1 else ''}",
                "dpe": ", ".join(x for x in (classe and f"classe {classe}", annee and f"construit en {annee}") if x)}

    r = st.session_state.get("resultat")
    if r:
        if r["note"]:
            st.info(r["note"])
        titre, couleur, conseil = NIVEAUX[r["fiabilite"]]
        position = 100 * (r["prix"] - r["bas"]) / (r["haut"] - r["bas"])
        # le libellé d'adresse vient d'un service externe : affiché en texte simple, hors du HTML
        st.subheader(r["bien"])
        st.text(r["lieu"] + (f" · {r['dpe']}" if r["dpe"] else ""))
        st.markdown(f"""<div class="carte">
<div class="prix">{euros(r['prix'])}</div>
<div class="sous">soit {euros(r['prix_m2'], 10)} par m², au niveau de prix de {jour(infos['au'])}</div>
<div class="piste"><div class="repere" style="left:{position:.1f}%"></div></div>
<div class="bornes"><span>{euros(r['bas'])}</span><span>{euros(r['haut'])}</span></div>
<div class="sous">Fourchette visée : 8 ventes sur 10</div>
<div class="badge" style="background:{couleur}">{titre}</div>
<div>{conseil}</div></div>""", unsafe_allow_html=True)
        if r["prix_m2_commune"]:
            ecart = r["prix_m2"] / r["prix_m2_commune"] - 1
            position = ("au même niveau" if abs(ecart) < 0.01
                        else f"{abs(ecart):.0%} {'au-dessus' if ecart > 0 else 'en dessous'}")
            st.write(f"**Repère local :** prix médian de {euros(r['prix_m2_commune'], 10)} par m² dans la commune pour "
                     f"ce type de bien sur les 12 derniers mois de données. Cette estimation est {position}."
                     .replace("%", "\u00a0%"))
        else:
            st.write("**Repère local :** trop peu de ventes récentes de ce type dans la commune pour donner un prix médian.")
        if r["dpe"]:
            ecart = r["prix"] - r["prix_v1"]
            effet = "aucune différence" if abs(ecart) < 1000 else f"{euros(abs(ecart))} de {'plus' if ecart > 0 else 'moins'}"
            st.write(f"**Apport du diagnostic :** sans la classe énergie ni l'année, l'estimation aurait été de "
                     f"{euros(r['prix_v1'])}. Avec : {effet}.")
        conseils = []
        if r["mode"].startswith("commune") and not r["note"]:
            conseils.append("l'adresse")
        if not r["dpe"]:
            conseils.append("la classe énergie et l'année de construction")
        if conseils:
            st.caption(f"Pour une estimation plus précise, ajoutez {' et '.join(conseils) if len(conseils) == 1 else ', puis '.join(conseils)}.")
        st.caption("Estimation statistique, sans visite du bien. Elle ne remplace pas une expertise.")

with onglet_methode:
    ev = infos["evaluation"]
    modes, ref = ev["modes"], ev["reference_mediane_commune"]
    v2, v1 = modes["adresse_dpe"], modes["adresse_dpe"]["v1_memes_ventes"]
    nb = lambda n: f"{n:,}".replace(",", "\u202f")
    st.markdown(f"""
#### Les données
- {nb(infos['ventes'])} ventes de logements dans les Yvelines, {depuis(infos['du'])} à {jour(infos['au'])} : Demandes de
  valeurs foncières (DGFiP, version géolocalisée d'Etalab, Licence Ouverte). Les ventes de plusieurs biens à la fois et
  les logements neufs sont écartés.
- Les diagnostics de performance énergétique publics de l'ADEME. {infos['part_dpe']:.0%} des ventes ont été reliées à
  leur diagnostic, par l'adresse et la surface, en ne gardant que ceux établis avant la vente ou dans les jours suivants.

#### La méthode
1. Un modèle (*gradient boosting*) apprend le prix au m² selon le lieu, la surface, les pièces, le terrain et la date.
   Avec l'adresse, il s'appuie aussi sur le prix des ventes les plus proches, toujours regroupées par 15 au moins.
2. Si vous donnez la classe énergie ou l'année de construction, une seconde version du modèle les prend en compte.
3. Deux autres modèles donnent le bas et le haut de la fourchette, corrigés sur des ventes récentes.
4. Un dernier modèle apprend dans quels cas le premier se trompe : c'est le niveau de fiabilité.

#### Ce que change le diagnostic
Comparaison sur les {nb(v2['ventes'])} mêmes ventes, {depuis(ev['test_du'])} à {jour(ev['test_au'])}, jamais vues par le
modèle.
""".replace("%", "\u00a0%").replace(" \u00a0%", "\u00a0%"))
    st.table({"": ["Erreur médiane", "Biens estimés à ±10 %", "Biens estimés à ±20 %", "Largeur de la fourchette",
                   "Biens en fiabilité élevée"],
              "V1, adresse": [pct(v1[k]) for k in ("erreur_mediane", "a_10pct", "a_20pct", "largeur_mediane", "part_elevee")],
              "V2, adresse et DPE": [pct(v2[k]) for k in ("erreur_mediane", "a_10pct", "a_20pct", "largeur_mediane")]
              + [pct(v2["par_niveau"]["elevee"]["part"])]})
    st.markdown(f"#### Sans diagnostic\nMesuré sur les {nb(ev['ventes_test'])} ventes de la même période.")
    adr, com = modes["adresse"], modes["commune"]
    st.table({"": ["Erreur médiane", "Biens estimés à ±10 %", "Biens estimés à ±20 %", "Vrai prix dans la fourchette"],
              "Avec l'adresse": [pct(adr[k]) for k in ("erreur_mediane", "a_10pct", "a_20pct", "couverture")],
              "Commune seule": [pct(com[k]) for k in ("erreur_mediane", "a_10pct", "a_20pct", "couverture")],
              "Sans modèle*": [pct(ref[k]) for k in ("erreur_mediane", "a_10pct", "a_20pct")] + ["–"]})
    st.caption("\\* À titre de comparaison : prix médian au m² de la commune multiplié par la surface, sans ce modèle. "
               f"Une erreur médiane de {pct(adr['erreur_mediane'])} signifie qu'une estimation sur deux est à moins de "
               f"{pct(adr['erreur_mediane'])} du vrai prix.")
    st.markdown(f"""
#### Les limites
- L'état intérieur, l'étage, la vue et les travaux ne figurent pas dans les données : ils expliquent une bonne partie de
  l'erreur.
- Les prix sont ceux de {jour(infos['au'])}, dernière période connue.
- Les biens rares (très grandes maisons, communes avec peu de ventes) sont mal estimés.
- L'écart de prix lié au diagnostic est une observation, pas une promesse de plus-value après travaux.

#### Vos données
L'adresse sert uniquement à situer le bien et n'est pas conservée. L'application compte les estimations et les visites
(type de bien et niveau de fiabilité), sans adresse, sans prix et sans identité.
""")
