# Public Service Intelligence

Projet pédagogique d’analyse des expériences publiées sur Services Publics+. Le but est de prédire un ressenti global et cinq aspects à partir du titre et de la description, puis de suivre la qualité de service.

**État du projet** — Squelette de travail. La configuration, le contrôle du CSV, la sélection des 17 variables, le dictionnaire, les données fictives et trois tests sont fournis. La navigation Streamlit contient trois pages de départ. Le nettoyage, les analyses, les modèles, les graphiques et les extensions restent à réaliser. Les notebooks sont des canevas. Voir [le plan des modules](docs/plan.md).

## Démarrer sous Windows avec PowerShell

Ouvre dans VS Code le dossier qui contient ce README. Utilise Python 3.11 ou 3.12. Depuis le terminal à la racine du projet, crée un environnement et installe uniquement le nécessaire pour E01.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Si tu utilises Python 3.12, remplace -3.11 par -3.12. Sélectionne ensuite l’interpréteur de .venv dans VS Code. Sous Linux ou macOS, crée l’environnement avec python3 -m venv .venv puis remplace .\.venv\Scripts\python.exe par .venv/bin/python.

## E01 · Vérifier puis sélectionner

Copie ton fichier d’origine dans `data/raw/export-experiences.csv`. Le premier appel vérifie uniquement les en-têtes. Le second crée ou remplace `data/interim/selected.parquet` et `reports/data_dictionary.csv`. Le CSV brut demeure intact.

```powershell
.\.venv\Scripts\python.exe -m psi.data
.\.venv\Scripts\python.exe -m psi.data --select
```

L’export de référence contient 70 colonnes dont 17 sont retenues. Le fichier est séparé par des points-virgules. Les canaux de communication d’un même avis sont séparés par des virgules. Pour le NLP, seules les colonnes title et description servent d’entrées. La colonne sentiment et les cinq aspects servent de cibles. Le code interne non_identifie correspond à une annotation non renseignée.

### Sans fichier réel

Pour découvrir le parcours sur un petit échantillon fictif, utilise un répertoire isolé. Le générateur refuse de remplacer un CSV existant.

```powershell
$env:PSI_ROOT = Join-Path $PWD "sandbox"
.\.venv\Scripts\python.exe -m psi.fixture
.\.venv\Scripts\python.exe -m psi.data --select
Remove-Item Env:PSI_ROOT
```

## Environnement pour la suite du TP

Installe les groupes selon l’étape. Le fichier requirements.txt regroupe les trois premiers et l’installation éditable. CamemBERT reste facultatif.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-data.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dl.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Pour CamemBERT, installe en plus requirements-camembert.txt. Les dépendances des extensions PostgreSQL, MLflow et FastAPI seront à ajouter si tu les réalises.

## Où travailler

| Emplacement | Utilisation |
|---|---|
| data/raw, interim, processed | Original, sélection, puis données nettoyées et partitions |
| notebooks | Explorer, visualiser et justifier les décisions |
| src/psi | Centraliser les fonctions réutilisables et les commandes Python |
| artifacts/<mode>/<run_id> | Stocker les modèles et prétraitements par exécution |
| reports/<mode>/<run_id> | Conserver les métriques et matrices de confusion |
| app/views | Relier les trois pages aux fonctions de psi |
| tests | Ajouter les contrôles à chaque étape |
| docs | Documenter les données et le modèle retenu |
| api et ext | Réserver les extensions facultatives |

Utilise config.run_paths pour séparer les sorties de chaque apprentissage. Réserve smoke au contrôle technique et fige le choix quick ou full avant l’évaluation finale. Crée les dossiers de sortie au moment d’écrire. Les chemins de la configuration sont prévus pour une installation éditable.

## Prochaine tâche

Après la sélection, ouvre notebooks/02_nettoyage.ipynb. Mesure les doublons par identifiant avant de définir ta règle, puis écris les fonctions dans src/psi/cleaning.py. Vérifie les résultats dans tests/test_cleaning.py.

Avant publication sur GitHub, vérifie les sorties des notebooks et les captures. Le .gitignore exclut les données de travail, les modèles et les rapports locaux. Aucun export réel ne doit être ajouté au dépôt.
