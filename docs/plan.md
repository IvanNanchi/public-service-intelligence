# Plan de développement

| Étape | Module dans src/psi | Travail à réaliser |
|---|---|---|
| E02 | `cleaning.py` | Lire selected.parquet. Isoler les conflits, valider les dates et écrire experiences.parquet. |
| E03 | `kpi.py` | Créer une table identifiant-canal avec la virgule. Filtrer la table principale par identifiant. Contrôler six mois complets avant toute comparaison. |
| E04 | `text.py` | Combiner title et description. Préserver les négations. Utiliser la même fonction en apprentissage et en prédiction. |
| E04 | `dataset.py` | Regrouper les textes identiques, figer les identifiants et contrôler les intersections. Interdire le test en mode smoke. |
| E05 et E08 | `classic.py` | Comparer DummyClassifier, TF-IDF + LogisticRegression et LinearSVC. Prévoir cinq sorties pour les aspects. |
| E06 et E08 | `bilstm.py` | Apprendre le vocabulaire sur le train, créer les DataLoaders, vérifier un petit lot et sauvegarder le meilleur état de validation. |
| E07, facultatif | `camembert.py` | Charger les dépendances à la demande. Documenter la troncature et le coût. |
| E05 à E09 | `model_io.py` | Définir ModelUnavailable et load_component avant la création du module d’évaluation. |
| E09 | `manifest.py` | Enregistrer les deux composants, le mode, les classes, les empreintes des données et les versions. |
| E09 | `evaluate.py` | Produire les métriques par classe et par aspect. Vérifier les composants avant le test et écrire le verrou après succès. |
| E05 et E10 | `explain.py` | Calculer les contributions des termes actifs. Vérifier que leur somme avec le biais reconstruit le score linéaire. |
| E10 | `inference.py` | Créer predict_experience pour le sentiment global et les cinq aspects. Ne pas enregistrer les saisies. |
| Après E12, facultatif | `topics.py` | Utiliser TF-IDF et NMF, faire valider les libellés, gérer les textes hors vocabulaire et versionner les thèmes. |

E11 relie les pages Streamlit aux modules. E12 vérifie le parcours complet, les tests et la documentation.
