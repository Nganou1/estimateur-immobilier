# Estimateur immobilier des Yvelines

Une application web qui estime le prix d'un logement en 30 secondes, avec une fourchette et un avis sur la confiance à
lui accorder.

> **Démo en ligne :** https://estimateur-yvelines.streamlit.app/ · **Vidéo commentée (1 min 47) :** [docs/demo.mp4](docs/demo.mp4)

[![Démonstration : une estimation fiable, puis un bien à faire vérifier par un expert](docs/apercu.gif)](docs/demo.mp4)

**Le problème.** Un prix estimé, seul, ne dit pas s'il est fiable. Un conseiller bancaire qui
valorise une garantie, ou un particulier qui vend, ne sait pas quand se méfier.

**Pour qui.** Particuliers, conseillers bancaires, agents immobiliers pour une première estimation.

**Le résultat.** Un modèle entraîné sur 33 748 ventes réelles, de janvier 2024 à juin 2026, et testé sur les 3 462 ventes
d'avril à juin 2026, qu'il n'avait jamais vues :

| | Avec l'adresse | Commune seule | Sans modèle (médiane de la commune × surface) |
| --- | --- | --- | --- |
| Erreur médiane | **11,2 %** | 12,8 % | 15,8 % |
| Biens estimés à ±10 % | 46 % | 40 % | 34 % |
| Biens estimés à ±20 % | 73 % | 67 % | 60 % |
| Vrai prix dans la fourchette (cible : 80 %) | 80 % | 82 % | – |

Le niveau de fiabilité fait bien le tri (mode adresse) : 9,1 % d'erreur médiane quand il est élevé, 12,4 % quand il est
moyen, 15,4 % quand l'application renvoie vers un expert (23 % des biens).

_Chiffres d'usage à ajouter après la mise en ligne._

## Décisions de conception

| Décision | Raison |
| --- | --- |
| Deux modèles : avec adresse, et commune seule | La localisation pèse le plus dans le prix. Sans adresse, l'erreur est différente : elle est mesurée et affichée à part. |
| Une fourchette calibrée plutôt qu'un prix seul | Les quantiles bruts sont trop étroits ; ils sont corrigés sur des ventes récentes, avec 80 % de couverture visée. |
| Un niveau « à faire vérifier par un expert » | Dire quand l'estimation n'est pas sûre est plus utile qu'un faux chiffre précis. |
| Test sur les derniers mois, jamais au hasard | En production, on estime demain avec les ventes d'hier. |
| Aucun prix de commune affiché sous 10 ventes | Une vente individuelle ne doit pas pouvoir être reconnue. |

## Comment l'erreur a été réduite

La première version faisait 12,2 % d'erreur médiane avec l'adresse, la version actuelle fait 11,2 % sur les mêmes ventes.
Les choix ont été faits sur un trimestre à part (janvier à mars 2026), pour ne pas régler le modèle sur les ventes du test :

| Essai | Erreur médiane, janvier à mars 2026 |
| --- | --- |
| Première version | 13,2 % |
| Erreur absolue au lieu de quadratique : les ventes atypiques pèsent moins | 12,5 % |
| + prix des ventes voisines, sur une grille de 100 m | 11,6 % |
| Forêts aléatoires, moyennes de plusieurs modèles | 11,5 à 11,9 % : pas de gain net, non retenus |

Changer d'algorithme n'apporte plus rien : ce qui manque est dans les données (état, étage, DPE, année de construction).
La prochaine piste est donc de croiser les ventes avec les diagnostics énergétiques de l'ADEME.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows ; sous Mac ou Linux : source .venv/bin/activate
pip install -r requirements.txt
```

## Données

[Demandes de valeurs foncières géolocalisées](https://www.data.gouv.fr/datasets/demandes-de-valeurs-foncieres-geolocalisees)
(DGFiP, Etalab, Licence Ouverte), département 78 :

- 2024 et 2025 : `https://files.data.gouv.fr/geo-dvf/latest/csv/ANNÉE/departements/78.csv.gz`
- premier semestre 2026 :
  [export filtré sur le département 78](https://tabular-api.data.gouv.fr/api/resources/4fa87df4-ac08-447f-8460-2daed16c2cfb/data/csv/?code_departement__exact=78)

Placer les fichiers dans `data/dvf/`, un par année (par exemple `78_2024.csv.gz`). Les données sont mises à jour en avril
et en octobre : il suffit d'ajouter le nouveau fichier et de relancer l'entraînement.

## Utilisation

```bash
python scripts/entrainer.py     # évalue, puis enregistre modele/estimateur.joblib
streamlit run app.py
python -m pytest                # tests (installer pytest au préalable)
```

Sans les vraies données : `python scripts/donnees_demo.py`, puis `python scripts/entrainer.py --demo`. L'application
affiche alors un bandeau rouge, car les prix sont inventés.

## Organisation

- `app.py` : l'interface Streamlit
- `estimateur/donnees.py` : du fichier brut à une ligne par vente
- `estimateur/modele.py` : prix, fourchette, fiabilité, évaluation
- `estimateur/voisinage.py` : prix des ventes voisines, regroupées par 15 au moins
- `estimateur/geocodage.py` : adresse vers coordonnées (service public de l'IGN)
- `estimateur/usage.py` : compteur d'estimations, sans donnée personnelle

Les ventes brutes ne sont pas publiées : le dépôt ne contient que le modèle, des moyennes par commune et des
moyennes de quartier qui combinent chacune au moins 15 ventes.

## Limites

- L'état du bien, l'étage, le DPE et la vue sont absents des données.
- Le compteur est un fichier local : sur un hébergement gratuit, il est remis à zéro à chaque redémarrage. Un stockage
  externe est nécessaire pour un suivi durable.
