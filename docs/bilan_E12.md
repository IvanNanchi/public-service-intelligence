# E12 · Recette de livraison du MVP

**MVP prêt pour présentation et publication après revue.** Les trois pages fonctionnent sur CPU et le formulaire transmet réellement chaque témoignage à FastAPI. Les six classes correspondent aux modèles E09. Une copie de travail distincte a permis de préparer et d’utiliser un jeu entièrement fictif dans un environnement neuf. Les ressources réelles restent à restaurer pour reproduire les performances de référence.

## Checklist de recette

| État | Contrôle | Résultat observé |
|---|---|---|
| Réussi | Non-régression | 41 tests avant intégration, **56 réussis** après intégration. Les tests existants de nettoyage couvrent schéma, copies strictes, versions contradictoires, valeurs manquantes, date invalide, délai nul et canaux multiples. Les tests de données, inférence et explication couvrent les groupes, les étiquettes, le rechargement et la somme des contributions. |
| Réussi | Contrat HTTP synthétique | TestClient sur des pipelines temporaires. Vie, disponibilité, retrait des poids après mise en cache, manifeste absent, saisies invalides, accents, titre absent, frontière de longueur, troncature, scores nuls, explication et confidentialité des erreurs. |
| Réussi | Chaîne réelle | Navigateur → Streamlit → FastAPI → pipelines. Appel PowerShell UTF-8 et comparaison des 18 classes affichées pour trois récits fictifs avec les pipelines rechargés séparément. Version annoncée identique. |
| Réussi | Panne et reprise | API arrêtée, message d’indisponibilité à la soumission et deux autres pages consultables. Redémarrage puis nouvelle recette sur les ressources réelles. |
| Réussi | Tableau de bord | 176 384 avis, 69,66 % négatifs, 83,99 % avec réponse datée et médiane de 3 jours. Téléphone 49 776, Île-de-France 37 439, intersection 11 660. Octobre–novembre 2026 compte 6 516 avis et ne permet pas la comparaison trimestrielle. Période vide puis réinitialisation vérifiées. |
| Réussi | Comparaison | Lecture des cinq F1 macro de validation et de l’unique ligne globale du test, matrice normalisée, détection et polarité des aspects, rapport smoke et référence E08. Les valeurs proviennent des CSV et JSON archivés. |
| Réussi | Installation distincte | Nouvelle copie, nouveau venv, dépendances du MVP sous contraintes. `pip check` réussi. 240 avis fictifs nettoyés, partitionnés (192 / 24 / 24), modèle classique entraîné uniquement sur le train fictif, sélection `demo-fictive` rechargée. POST avec explication validé aussi avec les poids réels depuis ce venv sans PyTorch. |
| Réussi | Intégrité | Les 35 CSV du test final, les deux traces E09 et le CSV source concordent avec le relevé initial conservé. Les empreintes des modèles, des partitions et du manifeste concordent avec les références E09. Un dernier relevé de 47 fichiers, incluant les Parquet, a été comparé de part et d’autre de la vérification en environnement neuf. |
| Réussi | Présentation | Trois captures Chrome réelles de 1 500 × 1 080 sous `docs/images/`. Vérification visuelle des agrégats, de la prédiction fictive et des métriques enregistrées. |
| Réussi | Hygiène Git | Vérification des noms des fichiers suivis, de l’index, des fichiers locaux candidats et des noms des objets historiques. Contrôle de signatures usuelles de secrets et inspection automatisée des sorties textuelles des 15 versions historiques de notebooks. Aucun nom d’export, de poids lourds ou de fichier de secrets détecté dans l’historique inspecté. |
| Non applicable | Nouvel entraînement réel ou nouveau test final | Les modèles réels et leur évaluation étaient figés. Seuls des fichiers de rapport sauvegardés ont servi à présenter les scores. |
| À vérifier avant publication | Relecture humaine | Revoir la sélection de fichiers, les captures et les sorties des notebooks. Un contrôle automatique de motifs ne garantit pas l’absence de toute information personnelle. |
| À vérifier sur une autre plateforme | Portabilité | Recette effectuée sous Windows x64, Python 3.14.2. Linux, macOS, comportement sous forte charge et installation neuve des dépendances neuronales hors MVP n’ont pas été testés. |

## Traces et limites

Le SHA-256 du manifeste actif est `18dd36524c182fd4403ef611805400ef8a7728cb0dbd39013fda56d98b2c22bf`. Le Parquet nettoyé a pour empreinte `1220935c912b1789c728c13d1298c082eb90a6ef420afac644b08ffc02bba22a`. Pour les fichiers Parquet, le relevé complet comparable couvre la recette en environnement neuf ; les premières lignes de la sortie du contrôle initial n’ont pas toutes été conservées. Les rapports du test E09 n’ont pas été régénérés.

Les contrôles HTTP de production locale utilisent un client réel ; les montées de charge et la disponibilité sur un réseau externe sortent du périmètre. Dans le venv neuf, Starlette signale une dépréciation de son adaptateur TestClient pour httpx. Les appels testés ont abouti. La prise en charge d’une future version de cet adaptateur devra être vérifiée lors d’une mise à jour des dépendances.

## Fichiers et démarrage

- Service et client : `api/main.py`, `api/schemas.py`, `app/api_client.py`, `app/views/analyse.py`, `src/psi/inference.py` et `src/psi/explain.py`.
- Installation et configuration : `pyproject.toml`, `requirements.txt`, `requirements-api.txt`, `requirements-app.txt`, `constraints-windows.txt` et `.streamlit/config.toml`.
- Tests : `tests/test_api.py`, `tests/test_api_client.py`, `tests/test_app_pages.py`.
- Présentation : [README](../README.md), [intégration FastAPI](bilan_fastapi.md), [reproduction](reproduction.md), [fiche données](data_card.md), [fiche modèle](model_card.md), [scénario de démonstration](demo.md) et les trois images référencées dans le README.

Commandes de lancement vérifiées depuis la racine dans deux terminaux avec le même environnement :

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
python -m streamlit run app/main.py --server.headless=true --server.port=8501
```

Le thème et la liaison de Streamlit à 127.0.0.1 sont configurés dans le dépôt. Les dossiers de données, de rapports et d’artefacts sont ignorés par Git ; leurs `.gitkeep` préservent l’arborescence. Les fins de ligne restent gérées par `.gitattributes`, avec les PNG déclarés binaires. La modification préexistante de `.gitignore` reste à examiner séparément.

## Publication manuelle

1. Vérifier `git status --short`, `git diff --check` et les liens du README. Relire les trois captures et les résultats affichés dans les notebooks destinés à GitHub.
2. Sélectionner explicitement le code, la configuration, les tests, les fiches et les captures validés. Contrôler `git diff --cached --stat` et `git diff --cached`. Conserver hors index les données, modèles, traces locales et répertoires virtuels.
3. Après cette revue, l’auteur peut créer le commit et le pousser sur la branche de son choix. La publication éventuelle porte sur le dépôt de code. Les serveurs de démonstration écoutent uniquement sur la boucle locale.
