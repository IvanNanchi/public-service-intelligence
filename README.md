# Public Service Intelligence

**Plateforme d’analyse des retours usagers et d’aide au pilotage de la qualité des services publics grâce au Machine Learning et au NLP.**

Public Service Intelligence est un projet personnel de Data Science qui exploite les témoignages en français publiés sur [Services Publics+](https://www.plus.transformation.gouv.fr/). Il vise à aider les responsables qualité à repérer les difficultés récurrentes, à identifier les démarches à examiner en priorité et à suivre leur évolution.

**Statut** — Le MVP Streamlit est disponible en local. Il réunit le tableau de bord des expériences publiées, la prédiction individuelle et la comparaison des modèles évalués.

[Objectif](#objectif) · [Plus-value](#plus-value) · [Architecture](#architecture) · [Stack technique](#stack-technique) · [Configuration minimale](#configuration-minimale)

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

Le projet repose sur un paquet Python commun, `psi`. Les notebooks servent à explorer les données et à documenter les choix. Les modules de `src/psi/` regroupent les traitements réutilisables par les scripts, les tests et l’interface.

### Flux de données cible

```mermaid
flowchart TD
    A["Export CSV · Services Publics+"] --> B["Sélection et contrôle qualité"]
    B --> C["Expériences nettoyées · Parquet"]
    C --> D["Agrégats et indicateurs métier"]
    C --> E["Préparation des textes et partitions"]
    E --> F["Entraînement et évaluation"]
    F --> G["Modèles et prétraitements retenus"]
    F --> H["Rapports de performance"]
    G --> I["Service de prédiction"]
    J["Nouveau témoignage"] --> I
    D --> K["Tableau de bord"]
    I --> L["Analyse NLP"]
    H --> M["Comparaison des modèles"]
    subgraph APP["Application Streamlit"]
        K
        L
        M
    end
```

Le tableau de bord s’appuie sur les annotations déclarées dans l’export. La page d’analyse utilisera les modèles enregistrés pour traiter un nouveau texte. Cette séparation permet de distinguer les observations historiques des prédictions.

### Organisation du dépôt

| Emplacement | Responsabilité |
|---|---|
| `data/raw/`, `data/interim/`, `data/processed/` | Conserver la source, les sélections intermédiaires et les données nettoyées. |
| `notebooks/` | Explorer les données, comparer les approches et interpréter les résultats. |
| `src/psi/config.py` | Centraliser les chemins, la graine aléatoire, les classes et les modes d’exécution. |
| `src/psi/data.py`, `cleaning.py`, `kpi.py` | Lire les données, traiter les doublons, vérifier les dates et calculer les indicateurs. |
| `src/psi/text.py`, `dataset.py`, `classic.py`, `bilstm.py`, `camembert.py` | Préparer les textes, constituer les partitions et entraîner les modèles. |
| `src/psi/evaluate.py`, `explain.py`, `inference.py` | Évaluer les performances, expliquer les prédictions et analyser une nouvelle saisie. |
| `artifacts/` et `reports/` | Séparer les modèles et prétraitements sauvegardés des rapports, métriques et figures. |
| `app/` | Regrouper le point d’entrée Streamlit et les trois vues du MVP. |
| `tests/` et `docs/` | Vérifier les traitements et documenter les choix techniques. |
| `api/` et `ext/` | Accueillir les extensions facultatives d’exposition des modèles, de stockage SQL et de suivi des expériences. |

## Stack technique

| Domaine | Technologies | Rôle dans le projet |
|---|---|---|
| Développement | Python, Git | Structurer le code en modules et versionner les évolutions. |
| Traitement des données | pandas, NumPy | Sélectionner les variables, fiabiliser les données et calculer les indicateurs. |
| Stockage local | PyArrow, Apache Parquet | Conserver les types des colonnes et éviter de relire le CSV à chaque analyse. |
| Analyse exploratoire | Jupyter, Matplotlib, Seaborn | Étudier les distributions, les tendances et les aspects fréquemment associés. |
| Machine Learning | scikit-learn, TF-IDF | Transformer les textes en variables numériques et comparer régression logistique et SVM linéaire. |
| Deep Learning | PyTorch | Entraîner un réseau bidirectionnel BiLSTM pour exploiter l’ordre des mots. |
| Interface et visualisation | Streamlit, Plotly | Afficher les indicateurs interactifs, analyser un texte et comparer les modèles. |
| Tests | unittest, pytest | Contrôler le schéma, les règles de nettoyage et la cohérence des calculs. |

**Extensions envisagées** — CamemBERT avec Hugging Face Transformers pour évaluer un modèle préentraîné en français, NMF pour découvrir des thèmes récurrents, FastAPI pour exposer les prédictions, PostgreSQL pour les requêtes analytiques et MLflow pour suivre les entraînements.

## Configuration minimale

Le traitement local du CSV fonctionne sur CPU. La configuration de base ne requiert ni GPU, ni base de données externe, ni clé d’API.

| Composant | Prérequis |
|---|---|
| Système | Windows, Linux ou macOS |
| Python | 3.11 minimum selon `pyproject.toml` |
| Environnement | `venv` et `pip` |
| Sélection et export | pandas ≥ 2.2 et < 4, PyArrow |
| Analyse interactive | Jupyter et les dépendances de `requirements-data.txt` |
| Données | Export CSV de Services Publics+ ou échantillon fictif généré localement |

Pour le corpus complet, prévoir de l’espace pour le CSV, les fichiers Parquet et les rapports. Les besoins en mémoire varient selon le volume chargé. Un GPU compatible avec PyTorch peut accélérer les entraînements neuronaux. Aucun seuil matériel minimal n’a été mesuré pour ces entraînements.

## Installation

Depuis la racine du dépôt, créer et activer un environnement virtuel.

**Windows · PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux et macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 1. Installer le paquet local

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

L’installation en mode éditable permet d’importer `psi` depuis les notebooks et les scripts. Les chemins de travail sont définis dans `src/psi/config.py`. La variable d’environnement `PSI_ROOT` permet d’utiliser un répertoire de données distinct.

### 2. Préparer les données

Télécharger le fichier CSV du jeu [Liste des expériences partagées par les usagers](https://www.data.gouv.fr/datasets/liste-des-experiences-partagees-par-les-usagers) publié par la Direction interministérielle de la transformation publique (DITP). Le placer dans `data/raw/export-experiences.csv`.

```bash
python -m psi.data
python -m psi.data --select
```

La première commande contrôle les colonnes attendues. La seconde produit `data/interim/selected.parquet` et `reports/data_dictionary.csv` en préservant le fichier source. Sur l’export de référence, 17 colonnes sur 70 sont retenues.

<details>
<summary>Tester la sélection sur des données fictives avec PowerShell</summary>

Dans une nouvelle session PowerShell avec l’environnement virtuel actif, exécuter les commandes suivantes. Les fichiers de démonstration restent dans le dossier `sandbox/`.

```powershell
$env:PSI_ROOT = Join-Path $PWD "sandbox"
python -m psi.fixture
python -m psi.data --select
Remove-Item Env:PSI_ROOT
```

</details>

### 3. Installer les composants
`python -m pip install -r requirements.txt`


Pour démarrer Jupyter après installation des dépendances d’analyse, exécuter `python -m jupyter lab`.

### 4. Lancer l’application locale

```powershell
python -m streamlit run app/main.py
```

Le **tableau de bord** filtre les expériences publiées par période, organisme, région de l’usager et canal. **Analyse NLP** prédit le ressenti et les cinq aspects d’un récit, puis explique le score global. **Comparaison des modèles** présente les rapports de validation et de test sauvegardés.

Chaque page indique les fichiers locaux dont elle a besoin. Le tableau de bord utilise le Parquet nettoyé, l’analyse requiert le manifeste et les modèles E09, et la comparaison lit les rapports du run. Les résultats de recette figurent dans le [bilan E11](docs/bilan_E11.md).


## Auteur

**Ivan Nanchi** · [GitHub](https://github.com/IvanNanchi)

Projet personnel indépendant fondé sur les données ouvertes de Services Publics+.
