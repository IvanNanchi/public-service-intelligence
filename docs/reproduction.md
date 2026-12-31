# Reproduire la démonstration locale

## Installation

Depuis la racine du dépôt, sous PowerShell, créer un environnement pour Python 3.14.2. La recette Windows x64 a utilisé uniquement le CPU. Les versions principales validées figurent dans `constraints-windows.txt`. Ce fichier fixe notamment scikit-learn à la version des pipelines joblib. Les dépendances transitives restent résolues par pip.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -c constraints-windows.txt -r requirements-app.txt
```

`requirements-api.txt` installe le paquet local, FastAPI, Pydantic, Uvicorn, httpx et le nécessaire pour charger les modèles classiques. `requirements-app.txt` ajoute Streamlit et Plotly. Pour travailler sur les notebooks, exécuter les tests neuronaux ou reproduire les entraînements historiques, `requirements.txt` inclut en plus Jupyter, matplotlib, seaborn, pytest, PyTorch et Transformers. La démonstration n’utilise aucun poids CamemBERT. La configuration minimale en RAM n’a pas été mesurée.

## A · Reprendre la sélection réelle

Restaurer depuis une copie locale de confiance les fichiers suivants, en conservant exactement l’arborescence. Un joblib est un objet Python sérialisé exécutable au chargement.

| Fonction | Chemins relatifs à la racine des ressources |
|---|---|
| Tableau de bord | `data/processed/experiences.parquet` |
| Prédiction | `artifacts/manifest.json` et les deux fichiers `logistique.joblib` et `aspects.joblib` dans `artifacts/quick/20261229T110115Z-d3eb24ac/classic/` |
| Comparaison E09 | `artifacts/quick/e09-d428f41ec33e/manifest.json` et les dossiers complets `reports/quick/e09-d428f41ec33e/validation/` et `test/` |
| Autres comparaisons | Les `resultats.json` des runs source sous `reports/quick/` et `reports/smoke/`, et le dossier `e08/` du run classique |
| Traçabilité de l’évaluation | `reports/e09_acces_test.json`, `reports/e09_succes_test.json` et `data/processed/splits.parquet` |

Si ces fichiers sont déjà à la racine du dépôt, les chemins par défaut conviennent. Sinon, définir `$env:PSI_ROOT` avec le chemin absolu de leur répertoire parent dans **les deux terminaux**. Pour un parcours réel, conserver le manifeste correspondant aux poids et aux rapports restaurés.

```powershell
# Terminal 1 avec l’environnement activé
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

```powershell
# Terminal 2, depuis la même racine
.\.venv\Scripts\Activate.ps1
$env:PSI_API_URL = 'http://127.0.0.1:8000'
$env:PSI_API_TIMEOUT = '20'
python -m streamlit run app/main.py
```

Ouvrir l’interface sur le port 8501. Vérifier la disponibilité des modèles avec `Invoke-RestMethod http://127.0.0.1:8000/ready`. La réponse indique la version chargée. Les routes et la requête PowerShell avec accents figurent dans le [bilan FastAPI](bilan_fastapi.md).

## B · Démonstration sur données fictives

Cette procédure a été exécutée dans une seconde copie de travail avec un environnement virtuel neuf, les dépendances application et un répertoire de ressources vide. Le jeu généré comporte 240 expériences nettoyées, dont 192 en train, 24 en validation et 24 réservées. Les mesures d’apprentissage de ce parcours servent au contrôle technique.

```powershell
# Choisir un répertoire neuf et conserver sa valeur pour le deuxième terminal
$env:PSI_ROOT = Join-Path $PWD ('sandbox/demo-' + [guid]::NewGuid())
python -m psi.fixture
python -m psi.data --select
python -m psi.cleaning
python -m psi.dataset
python -m psi.classic --mode quick
python -c "from psi import config,manifest; run=next(config.REPORTS.glob('quick/*/classic/resultats.json')).parents[1].name; manifest.figer(manifest.construire('demo-fictive',run,'logistique'))"
```

Lancer les deux commandes serveur du parcours A. Copier la valeur complète de `PSI_ROOT` dans le terminal Streamlit. Le tableau de bord utilise alors les avis inventés et la comparaison affiche le rapport de validation classique. Ce parcours ne produit pas de rapport final de test. Le manifeste ne peut être figé qu’une fois dans ce répertoire. Pour terminer la démonstration, arrêter les processus puis retirer la variable avec `Remove-Item Env:PSI_ROOT` dans chaque terminal.

## Retrouver l’analyse de référence

L’export de la DITP couvre les publications du **22 mars 2019 au 24 décembre 2026**. Le CSV attendu est `data/raw/export-experiences.csv`. Son SHA-256 est `62fa863d9eb61e38e3d9a20a2529baa8ecd2eb5ffafd172387b927eb325e3a28`. Un téléchargement ultérieur peut différer. La date de téléchargement d’origine n’est pas documentée. [Jeu de données officiel](https://www.data.gouv.fr/datasets/liste-des-experiences-partagees-par-les-usagers)

`Get-FileHash data/raw/export-experiences.csv -Algorithm SHA256` permet d’identifier la copie. Pour **consulter** l’analyse réalisée, utiliser les rapports restaurés et les bilans E04 à E11. Pour **rejouer la préparation et la validation** sur cet export, travailler dans une nouvelle racine, y copier le CSV et les partitions figées, puis exécuter successivement `python -m psi.data --select`, `python -m psi.cleaning`, puis `python -m psi.classic --mode quick`. Le classifieur lit les partitions existantes et écrit son propre run. L’étape historique de création des partitions était `python -m psi.dataset`. Les anciens résultats du test restent la référence E09. Une nouvelle expérimentation destinée à mesurer la généralisation demande un protocole indépendant.

Pour lancer la suite complète, installer les dépendances de développement puis utiliser le répertoire temporaire dédié à pytest :

```powershell
python -m pip install -r requirements.txt
$recette = Join-Path $env:TEMP ('psi-tests-' + [guid]::NewGuid())
python -m pytest -q -p no:cacheprovider --basetemp $recette
```

Les scénarios de test utilisent des données fictives et des modèles temporaires. Linux et macOS n’ont pas fait l’objet d’une recette.
