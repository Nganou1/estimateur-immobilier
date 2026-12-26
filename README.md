# Estimateur immobilier des Yvelines

Une application web qui estime le prix d'un logement en 30 secondes, avec une fourchette et un avis sur la confiance à
lui accorder.

> **Démo en ligne :** _lien à ajouter après la mise en ligne_ · **Vidéo :** _à ajouter_

**Le problème.** Les estimateurs en ligne donnent un chiffre sans dire s'il est fiable. Un conseiller bancaire qui
valorise une garantie, ou un particulier qui vend, ne sait pas quand se méfier.

**Pour qui.** Particuliers, conseillers bancaires, agents immobiliers pour une première estimation.

**Le résultat.** _À compléter avec les chiffres affichés par `scripts/entrainer.py` sur les vraies ventes, puis avec
l'usage réel._

## Décisions de conception

| Décision | Raison |
| --- | --- |
| Deux modèles : avec adresse, et commune seule | La localisation pèse le plus dans le prix. Sans adresse, l'erreur est différente : elle est mesurée et affichée à part. |
| Une fourchette calibrée plutôt qu'un prix seul | Les quantiles bruts sont trop étroits ; ils sont corrigés sur des ventes récentes, avec 80 % de couverture visée. |
| Un niveau « à faire vérifier par un expert » | Dire quand l'estimation n'est pas sûre est plus utile qu'un faux chiffre précis. |
| Test sur les derniers mois, jamais au hasard | En production, on estime demain avec les ventes d'hier. |
| Aucun prix de commune affiché sous 10 ventes | Une vente individuelle ne doit pas pouvoir être reconnue. |

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows ; sous Mac ou Linux : source .venv/bin/activate
pip install -r requirements.txt
```

## Données

Demandes de valeurs foncières géolocalisées (DGFiP, Etalab, Licence Ouverte), département 78, un fichier par année :

`https://files.data.gouv.fr/geo-dvf/latest/csv/ANNÉE/departements/78.csv.gz`

Placer les fichiers dans `data/dvf/` en les renommant par année : `78_2024.csv.gz`, `78_2025.csv.gz`, `78_2026.csv.gz`.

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
- `estimateur/geocodage.py` : adresse vers coordonnées (service public de l'IGN)
- `estimateur/usage.py` : compteur d'estimations, sans donnée personnelle

Les ventes brutes ne sont pas publiées : le dépôt ne contient que le modèle et des moyennes par commune.

## Limites

- L'état du bien, l'étage, le DPE et la vue sont absents des données.
- Le compteur est un fichier local : sur un hébergement gratuit, il est remis à zéro à chaque redémarrage. Un stockage
  externe est nécessaire pour un suivi durable.
