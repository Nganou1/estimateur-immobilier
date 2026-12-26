"""Entraîne le modèle à partir des fichiers DVF.

    python scripts/entrainer.py                    # tous les fichiers data/dvf/*.csv.gz
    python scripts/entrainer.py --demo             # données fictives, pour essayer l'application
"""
import argparse
import json
import platform
import sys
from datetime import date
from pathlib import Path

import joblib
import sklearn

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from estimateur.donnees import lire_dvf, numero_mois, une_ligne_par_vente  # noqa: E402
from estimateur.dpe import COLONNES, lire_dpe, rapprocher  # noqa: E402
from estimateur.modele import entrainer_tout, evaluer, table_communes  # noqa: E402
from estimateur.voisinage import construire_carte  # noqa: E402

sys.path.insert(0, str(RACINE / "scripts"))
from donnees_demo import dpe_fictifs  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demo", action="store_true", help="utilise data/demo/ (données fictives)")
    a = p.parse_args()
    dossier = RACINE / "data" / ("demo" if a.demo else "dvf")
    fichiers = sorted(dossier.glob("*.csv*"))
    if not fichiers:
        sys.exit(f"Aucun fichier dans {dossier}. Voir la section « Données » du README.")

    print("Lecture :", ", ".join(f.name for f in fichiers))
    ventes, entonnoir = une_ligne_par_vente(lire_dvf(fichiers))
    for etape, n in entonnoir.items():
        print(f"  {n:>8,}  {etape}".replace(",", " "))

    fichier_dpe = next(iter(sorted((RACINE / "data" / "dpe").glob("*.csv*"))), None) if not a.demo else None
    if fichier_dpe:
        ventes[COLONNES] = rapprocher(ventes, lire_dpe(fichier_dpe))[COLONNES]
    elif a.demo:
        ventes[COLONNES] = dpe_fictifs(ventes)
    else:
        sys.exit("Aucun fichier DPE dans data/dpe. Voir la section « Données » du README.")
    print(f"  {ventes['classe_energie'].notna().mean():.0%} des ventes reliées à leur DPE")

    print("Évaluation sur les 3 derniers mois…")
    bilan = evaluer(ventes)
    print(f"  médiane de commune × surface : {bilan['reference_mediane_commune']['erreur_mediane']:.1%} d'erreur médiane")
    for mode, m in bilan["modes"].items():
        v1 = f" (V1 sur les mêmes ventes : {m['v1_memes_ventes']['erreur_mediane']:.1%})" if "v1_memes_ventes" in m else ""
        print(f"  {mode:<12}: {m['erreur_mediane']:.1%} d'erreur médiane sur {m['ventes']} ventes{v1}, "
              f"fourchette juste {m['couverture']:.0%} du temps")
        for n, v in m["par_niveau"].items():
            print(f"      {n:<8} {v['part']:.0%} des biens" + (f", erreur {v['erreur_mediane']:.1%}" if v["erreur_mediane"] else ""))

    print("Entraînement final sur toutes les ventes…")
    communes = table_communes(ventes)
    modeles = entrainer_tout(ventes, communes, mois_calibration=3)
    infos = {"demo": a.demo, "ventes": len(ventes), "du": str(ventes["date"].min().date()),
             "au": str(ventes["date"].max().date()), "dernier_mois": int(numero_mois(ventes["date"]).max()),
             "entraine_le": str(date.today()), "scikit_learn": sklearn.__version__,
             "python": platform.python_version(), "entonnoir": entonnoir,
             "part_dpe": float(ventes["classe_energie"].notna().mean()), "evaluation": bilan}

    sortie = RACINE / ("modele_demo" if a.demo else "modele")
    sortie.mkdir(parents=True, exist_ok=True)
    joblib.dump({"modeles": modeles, "communes": communes, "carte": construire_carte(ventes), "infos": infos},
                sortie / "estimateur.joblib", compress=3)
    (sortie / "infos.json").write_text(json.dumps(infos, ensure_ascii=False, indent=2), encoding="utf-8")
    taille = (sortie / "estimateur.joblib").stat().st_size / 1e6
    print(f"Modèle enregistré : {sortie / 'estimateur.joblib'} ({taille:.1f} Mo)")


if __name__ == "__main__":
    main()
