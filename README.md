<p align="center"><img src="docs/banner.png" alt="Estimateur immobilier des Yvelines" width="100%"></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-0B1A4A?style=flat-square&logo=python&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-0B1A4A?style=flat-square&logo=scikitlearn&logoColor=white">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-0B1A4A?style=flat-square&logo=pandas&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-0B1A4A?style=flat-square&logo=streamlit&logoColor=white">
  <img alt="pytest" src="https://img.shields.io/badge/pytest-0B1A4A?style=flat-square&logo=pytest&logoColor=white">
  <img alt="Données réelles" src="https://img.shields.io/badge/Donn%C3%A9es%20r%C3%A9elles-0B1A4A?style=flat-square">
</p>

# Estimateur immobilier des Yvelines

Une application web qui estime le prix d'un logement en 30 secondes, avec une fourchette et un avis sur la confiance à
lui accorder.

> **Application en ligne :** https://estimateur-yvelines.streamlit.app/
>
> **Vidéos commentées sur YouTube :** [de la V1 à la V2 (1 min 25)](https://youtu.be/1KKBV_zNc1U) ·
> [la V1 (1 min 47)](https://youtu.be/Jphula5NCfE). Les fichiers sont aussi dans [`docs/`](docs).

[![Démonstration : deux appartements de même adresse et de même surface, que la V2 sait distinguer grâce au diagnostic énergétique](docs/apercu.gif)](https://youtu.be/1KKBV_zNc1U)

**Le problème.** Un prix estimé, seul, ne dit pas s'il est fiable. Un conseiller bancaire qui
valorise une garantie, ou un particulier qui vend, ne sait pas quand se méfier.

**Pour qui.** Particuliers, conseillers bancaires, agents immobiliers pour une première estimation.

**Le résultat.** Un modèle entraîné sur 33 748 ventes réelles, de janvier 2024 à juin 2026, et testé sur les ventes
d'avril à juin 2026, qu'il n'avait jamais vues.

## De la V1 à la V2

La V1 donnait le même prix à deux logements identiques sur le papier, l'un classé C et construit en 2010, l'autre classé
F et construit en 1975. La V2 ajoute la **classe énergie** et l'**année de construction**, issues des diagnostics publics
de l'ADEME. Comparaison sur exactement les mêmes 2 008 ventes :

| | V1, adresse | V2, adresse et DPE |
| --- | --- | --- |
| Erreur médiane | 10,4 % | **9,6 %** |
| Biens estimés à ±10 % | 49 % | 52 % |
| Biens estimés à ±20 % | 76 % | 80 % |
| Largeur médiane de la fourchette | 48 % du prix | 41 % du prix |
| Biens en fiabilité élevée | 46 % | 70 % |

Le gain est de 0,8 point, entre 0,3 et 1,2 avec 95 % de confiance (4 000 rééchantillonnages).

**La V1 n'a pas été jetée.** Elle reste le moteur de l'application quand le DPE est inconnu, et l'application affiche les
deux prix côte à côte quand il est renseigné. Le code de la V1 est dans
[cette version du dépôt](https://github.com/Nganou1/estimateur-immobilier/tree/56dfab46952717cac35ad06c7d3297ce8403ef2a).

Sans DPE, sur l'ensemble des 3 462 ventes de la période :

| | Avec l'adresse | Commune seule | Sans modèle (médiane de la commune × surface) |
| --- | --- | --- | --- |
| Erreur médiane | 11,2 % | 12,8 % | 15,8 % |
| Biens estimés à ±10 % | 46 % | 40 % | 34 % |
| Biens estimés à ±20 % | 73 % | 67 % | 60 % |
| Vrai prix dans la fourchette (cible : 80 %) | 80 % | 82 % | – |

_Chiffres d'usage à ajouter après la mise en ligne._

## Décisions de conception

| Décision | Raison |
| --- | --- |
| Deux modèles : avec adresse, et commune seule | La localisation pèse le plus dans le prix. Sans adresse, l'erreur est différente : elle est mesurée et affichée à part. |
| Une fourchette calibrée plutôt qu'un prix seul | Les quantiles bruts sont trop étroits ; ils sont corrigés sur des ventes récentes, avec 80 % de couverture visée. |
| Un niveau « à faire vérifier par un expert » | Dire quand l'estimation n'est pas sûre est plus utile qu'un faux chiffre précis. |
| Test sur les derniers mois, jamais au hasard | En production, on estime demain avec les ventes d'hier. |
| Un DPE accepté seulement s'il est antérieur à la vente (15 jours de marge) | Un diagnostic fait après les travaux de l'acheteur donnerait au modèle une information du futur. |
| Deux champs facultatifs | La classe énergie figure sur toute annonce de vente, mais un propriétaire peut ne pas l'avoir sous la main. |
| Aucun prix de commune affiché sous 10 ventes | Une vente individuelle ne doit pas pouvoir être reconnue. |

## Comment l'erreur a été réduite

Avec l'adresse et sans DPE, la toute première version faisait 12,2 % d'erreur médiane ; la V1 publiée fait 11,2 % sur les
mêmes ventes, et la V2 descend à 9,6 % quand le DPE est connu.
Les choix ont été faits sur un trimestre à part (janvier à mars 2026), pour ne pas régler le modèle sur les ventes du test :

| Essai | Erreur médiane, janvier à mars 2026 |
| --- | --- |
| Première version | 13,2 % |
| Erreur absolue au lieu de quadratique : les ventes atypiques pèsent moins | 12,5 % |
| + prix des ventes voisines, sur une grille de 100 m | 11,6 % |
| Forêts aléatoires, moyennes de plusieurs modèles | 11,5 à 11,9 % : pas de gain net, non retenus |

Changer d'algorithme n'apportait plus rien : ce qui manquait était dans les données, d'où la V2. Sur le même trimestre de
réglage, pour les 1 873 ventes reliées à leur DPE :

| Essai | Erreur médiane |
| --- | --- |
| V1 | 10,5 % |
| + classe énergie | 10,0 % |
| + année de construction | 9,5 % |
| + les deux | 9,5 %, et plus de biens à ±10 % et ±20 % : retenu |
| + l'étage | 9,3 % : gain trop faible pour demander un champ de plus, non retenu |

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

[Diagnostics de performance énergétique](https://www.data.gouv.fr/datasets/dpe-logements-existants-depuis-juillet-2021/)
des logements existants (ADEME, Licence Ouverte), à filtrer sur le département 78 et à placer dans `data/dpe/`. Les
colonnes utiles sont listées dans `estimateur/dpe.py`. Les deux bases n'ont pas d'identifiant commun : 58 % des ventes
ont été reliées à leur diagnostic, par la commune, l'adresse et la surface.

Placer les fichiers de ventes dans `data/dvf/`, un par année (par exemple `78_2024.csv.gz`). Les données sont mises à jour en avril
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
- `estimateur/dpe.py` : rapprochement entre une vente et son diagnostic énergétique
- `estimateur/voisinage.py` : prix des ventes voisines, regroupées par 15 au moins
- `estimateur/geocodage.py` : adresse vers coordonnées (service public de l'IGN)
- `estimateur/usage.py` : compteur d'estimations, sans donnée personnelle

Les ventes brutes ne sont pas publiées : le dépôt ne contient que le modèle, des moyennes par commune et des
moyennes de quartier qui combinent chacune au moins 15 ventes.

## Limites

- L'état intérieur, l'étage et la vue sont absents du modèle.
- L'écart de prix lié au DPE est une observation, pas une promesse de plus-value après travaux.
- Le compteur est un fichier local : sur un hébergement gratuit, il est remis à zéro à chaque redémarrage. Un stockage
  externe est nécessaire pour un suivi durable.

---

### Autres projets

| [**Groupe Orvane**](https://github.com/Nganou1/orvane-powerbi) | [**Horizon_Contrat**](https://github.com/Nganou1/horizon-contrat-excel) | [**Process mining achats**](https://github.com/Nganou1/process-mining-achats) | [**Projets IA & ML**](https://github.com/Nganou1/projets-ia) |
|---|---|---|---|
| Power BI · 143 mesures DAX · RLS | Excel expert · Power Pivot · VBA | Python · PM4Py · audit SI | Python · machine learning · deep learning |

[Tous mes dépôts](https://github.com/Nganou1?tab=repositories) · [LinkedIn](https://www.linkedin.com/in/franck-nankeng-51b43b297/)
