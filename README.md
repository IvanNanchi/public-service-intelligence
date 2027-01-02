# Public Service Intelligence

**Plateforme d’analyse des retours usagers et d’aide au pilotage de la qualité des services publics grâce au Machine Learning et au NLP.**

Public Service Intelligence est un projet personnel de Data Science qui exploite les témoignages en français publiés sur [Services Publics+](https://www.plus.transformation.gouv.fr/). Il vise à aider les responsables qualité à repérer les difficultés récurrentes, à identifier les démarches à examiner en priorité et à suivre leur évolution.

**Statut** — Le MVP Streamlit est disponible en local. Il réunit le tableau de bord des expériences publiées, la prédiction individuelle via FastAPI et la comparaison des modèles évalués.

[Architecture](#architecture) · [Résultats](#résultats) · [Démarrage local](#démarrage-local)

## Lire le travail réalisé

Ouvrir les trois notebooks dans cet ordre. Chaque tableau enregistré sert de point de départ à l’étape suivante.

| Notebook | Question | Résultat à retrouver |
|---|---|---|
| [01 · Audit](notebooks/01_audit.ipynb) | Quelles colonnes garder dans le CSV ? | `selected.parquet`, avec toutes les lignes et les 17 colonnes utiles. |
| [02 · Nettoyage](notebooks/02_nettoyage.ipynb) | Quand deux lignes représentent-elles la même expérience ? | `experiences.parquet`, avec une ligne par expérience et le délai de première réponse. |
| [03 · Analyse](notebooks/03_eda.ipynb) | Que disent ces expériences sur les services ? | Les effectifs, proportions, graphiques et conclusions dans `reports/eda/`. |

Les étapes suivent la même convention pour la suite du projet. Le notebook montre les opérations dans leur ordre d’exécution. Une règle de calcul réutilisée va dans le module de l’étape, avec un nom explicite et un commentaire en français. Les chemins de fichiers se trouvent dans `src/psi/config.py`. Le [tableau des colonnes](src/psi/colonnes.csv) explique les choix de sélection.

## Objectif

Un même témoignage peut saluer la qualité de l’accueil tout en signalant une difficulté à obtenir une réponse. Une note globale suffit rarement à déterminer quelle partie du service mérite une intervention.

> « La conseillère a pris le temps de m’expliquer la démarche. Trois semaines plus tard, j’attends toujours une réponse à ma demande. »  
> *Exemple fictif*

Le projet vise à relier trois niveaux d’analyse.

1. **Comprendre le ressenti global** en classant chaque témoignage comme positif, neutre ou négatif.
2. **Localiser la difficulté** en distinguant cinq dimensions du service. L’accessibilité, la clarté de l’information, la relation avec les agents, la réactivité et la simplicité des démarches peuvent recevoir des appréciations différentes dans un même récit.
3. **Orienter les actions d’amélioration** en rapprochant les difficultés signalées des organismes concernés, des canaux de contact, des périodes et des délais de première réponse.

## Plus-value

| Question d’une équipe qualité | Ce que le projet apporte |
|---|---|
| Quel problème touche le plus de témoignages ? | Un classement par volume de mentions négatives pour estimer l’ampleur du problème. |
| Quel aspect est le plus souvent critiqué lorsqu’il est évoqué ? | Une comparaison des proportions négatives avec le nombre d’avis renseignés pour chaque aspect. |
| Où approfondir l’analyse ? | Des filtres par organisme, région de l’usager et canal, avec un comptage unique des expériences multicanales. |
| La situation évolue-t-elle ? | Un suivi conjoint des volumes et des taux sur des périodes complètes de même durée. |

**Exemple sur les 176 384 expériences de l’export analysé.** L’accessibilité concentre le plus grand nombre de mentions négatives, avec **85 860 avis**. La réactivité présente la proportion négative la plus élevée, avec **81,48 %** des 53 301 avis renseignant cet aspect. Une équipe peut ainsi cibler l’accessibilité pour agir sur le plus grand volume de signalements et examiner la réactivité pour comprendre pourquoi elle est si souvent critiquée.


## Architecture

```mermaid
flowchart LR
    N[Navigateur] --> S[Streamlit · 8501]
    S -->|Tableau de bord| D[Parquet nettoyé]
    S -->|Comparaison| R[Rapports E09]
    S -->|Analyse NLP| C[Client HTTP]
    C -->|POST /predict| A[FastAPI · 8000]
    A --> E[psi.inference et psi.explain]
    E --> M[Manifeste et deux pipelines TF-IDF]
```

| Emplacement | Rôle |
|---|---|
| `src/psi/` | Sélection des variables, nettoyage, indicateurs, apprentissage et inférence |
| `api/` | Validation Pydantic et routes FastAPI servies par Uvicorn |
| `app/` | Trois pages Streamlit, graphiques Plotly et client httpx |
| `notebooks/`, `tests/` | Analyses documentées et tests de non-régression |
| `data/`, `artifacts/`, `reports/` | Données locales, modèles et rapports de mesure |

pandas et PyArrow assurent la lecture des données et les agrégations. Scikit-learn fournit les pipelines TF-IDF et les classifieurs classiques. PyTorch et Transformers ont servi aux expériences neuronales.

## Résultats

**Les annotations historiques** décrivent 176 384 expériences publiées du 22 mars 2019 au 24 décembre 2026. **Les prédictions** estiment les annotations d’un nouveau récit à partir de son titre et de sa description. Pour éviter qu’un même texte compte à la fois dans l’entraînement et l’évaluation, les textes identiques après harmonisation restent dans la même partition. Le mode quick a utilisé 16 000 avis d’entraînement.

| Famille | Accuracy de validation (2 000 avis) | F1 macro de validation |
|---|---:|---:|
| Majoritaire | 68,75 % | 0,2716 |
| Logistique TF-IDF | 86,50 % | **0,6791** |
| SVM linéaire TF-IDF | 89,40 % | 0,6497 |
| BiLSTM | 80,00 % | 0,6469 |
| CamemBERT, encodeur gelé | 77,05 % | 0,6399 |

La logistique obtient le meilleur F1 macro, qui donne le même poids aux trois classes. Sur le **test final de 2 000 autres avis**, elle atteint **84,50 % d’accuracy et 0,6678 de F1 macro**. Elle retrouve 37 neutres sur 133. Les cinq classifieurs d’aspects obtiennent en moyenne 0,6028 de F1 de polarité sur la validation et 0,5672 sur le test. Les résultats par classe, les matrices et les limites sont détaillés dans la [fiche modèle](docs/model_card.md).

### Aperçu de l’application

![Tableau de bord comparant volumes et proportions négatives sur les cinq aspects](docs/images/tableau-de-bord.png)

![Résultats et contributions du modèle pour un témoignage mixte fictif](docs/images/analyse-nlp.png)

![Comparaison des cinq familles sur la validation quick](docs/images/comparaison.png)

## Démarrage local

La démonstration fonctionne sur CPU. Utiliser Python 3.14.2 sous Windows pour reproduire l’environnement validé. Le clone contient le code et les captures. Les données, rapports et modèles réels doivent être restaurés depuis une copie locale de confiance. Un parcours entièrement fictif permet de tester l’application sans ces ressources. [Guide d’installation et de reproduction](docs/reproduction.md)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c constraints-windows.txt -r requirements-app.txt
# Terminal 1
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
# Terminal 2, depuis la même racine
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Ouvrir [Streamlit](http://127.0.0.1:8501) et la [documentation interactive de l’API](http://127.0.0.1:8000/docs). `GET /health` indique si le serveur répond, `GET /ready` vérifie les modèles et `POST /predict?explain=true` renvoie les six classes et les contributions au score global. Le tableau de bord et la comparaison restent disponibles si FastAPI est arrêté.

## Données et perspectives

Pour préparer deux contextes autonomes puis effectuer la recette distante après revue des ressources, suivre le [guide Vercel et Streamlit Community Cloud](docs/deployment_v1.md). Le [bilan E13](docs/bilan_E13.md) présente les tests locaux, les tailles et les limites de confidentialité.

La source est l’export Services Publics+ de la DITP. Les témoignages publiés représentent les usagers qui ont choisi de partager leur expérience. Le tableau de bord sert à prioriser une lecture qualitative. [Source officielle](https://www.data.gouv.fr/datasets/liste-des-experiences-partagees-par-les-usagers) · [Fiche données](docs/data_card.md)

Le fine-tuning complet de CamemBERT, la découverte de thèmes et l’analyse par lot restent des perspectives. Le [scénario de démonstration](docs/demo.md) propose un parcours de trois minutes. Le [bilan de recette](docs/bilan_E12.md) indique les contrôles exécutés.

## Auteur

**Ivan Nanchi** · [GitHub](https://github.com/IvanNanchi)

Projet personnel indépendant fondé sur les données ouvertes de Services Publics+.
