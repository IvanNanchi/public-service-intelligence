# E13 · Préparation locale de la V1

**Les deux contextes sont prêts pour revue. La diffusion publique de la projection réelle reste en attente d’une décision de confidentialité.** La recette a utilisé Windows x64, Python 3.14.2 et le CPU. Le dépôt de développement est resté sur `coding`, à partir de `3195ac1`.

## Ce que contient le lot

Le script `scripts/prepare_deploy.py` assemble les sources par liste blanche, valide le manifeste historique et les partitions avec le code E09, copie les poids puis revérifie leurs empreintes. L’assemblage intermédiaire devient un nouveau dossier seulement à la fin. Un nom déjà utilisé est refusé. `dist/deploy/v1-revue/` est le lot utilisé pour la recette interprocessus. Les deux fichiers de contrôle situés à côté de ses racines sont destinés à la revue locale.

| Racine | Composition | Taille des fichiers préparés |
|---|---|---:|
| Backend · 18 fichiers | Point d’entrée ASGI, configuration Vercel et Python, requirements, `api/`, modules `psi/` nécessaires à E10, manifeste actif et paire de joblib | 9 972 257 octets |
| Frontend · 44 fichiers | `app/main.py`, trois pages, modules locaux `app/psi/` et schéma `app/api/`, thème et exemple de secrets, requirements, projection, métadonnées et rapports agrégés | 2 400 295 octets |

Le backend contient 1 724 168 octets pour la logistique globale et 8 221 946 pour les cinq classifieurs d’aspects. Le runtime conserve la vérification des chemins, des empreintes, des classes et des sorties de contrôle au chargement ; il peut repartir à froid. La provenance des partitions est contrôlée lors de la préparation. Les partitions, données d’apprentissage, rapports individuels et réseaux neuronaux restent sur la machine de développement.

Côté interface, le Parquet de 2 323 272 octets conserve les dates de publication, dimensions filtrables, sentiments, états d’aspect, présence de réponse et délais. L’ID séquentiel est attribué après permutation et n’utilise pas l’ID public. Aucun fichier de correspondance. Les archives de comparaison sont projetées sur les mesures, matrices et métadonnées employées à l’écran. Le manifeste frontend est un résumé pour afficher la version et les effectifs. L’original complet est côté backend.

## Résultats de recette

| Contrôle | Observation locale |
|---|---|
| Environnements | Deux venv Windows indépendants, installation des profils de déploiement et `pip check` réussis. Uvicorn ajouté ensuite au seul banc d’essai backend. Le frontend fonctionne sans scikit-learn installé. |
| Dépendances | Backend FastAPI 0.170.7, Pydantic 2.14.4, scikit-learn 1.10.0, NumPy 2.5.5, SciPy 1.18.1, Joblib 1.6.0 et pandas 3.1.2. Frontend Streamlit 1.69.0, Plotly 7.3.0, httpx 0.28.1, PyArrow 26.0.1, pandas et Pydantic. |
| Linux | Roues binaires CPython 3.14 / manylinux x86-64 résolues et téléchargées pour les deux profils. **Linux non testé** en exécution. Seule la distribution WSL interne à Docker Desktop a été trouvée. |
| Taille estimée | 21 roues backend, 257 147 992 octets décompressés. Avec les fichiers du contexte : **267 120 249 octets**, avant traitements et ajouts du build Vercel. Frontend : 41 roues, 443 410 653 octets décompressés. Une résolution croisée depuis Windows peut inclure des dépendances conditionnelles supplémentaires. |
| Disponibilité et clé | Service généré démarré deux fois sur la boucle locale avec TLS. Première disponibilité mesurée à 12,56 s puis 4,22 s, temps de démarrage et chargement compris. Tests sur absence de clé, clé incorrecte/absente et requête autorisée. Après import et chargement, le working set Windows mesuré dans un processus backend isolé est de 208 973 824 octets. Cette observation ponctuelle ne mesure ni le pic sous charge ni la latence cloud. |
| Tableau de bord | 176 384 expériences, 69,66 % de ressentis négatifs, 83,99 % avec réponse datée et médiane de 3 jours. Téléphone 49 776, Île-de-France 37 439, intersection 11 660, octobre–novembre 2026 6 516. |
| Trois pages | AppTest dans le venv frontend avec les fichiers du contexte réel. Appels HTTPS au processus backend séparé, nom DNS et autorité temporaires de test. Pour chacun des trois exemples fictifs, les six classes et la version affichées concordent avec E10 exécuté dans un processus de référence. |
| Panne et reprise | Backend arrêté, soumission signalée indisponible, tableau de bord et comparaison consultables. Après redémarrage, la soumission mixte redonne Neutre. Les F1 de validation et de test affichés concordent avec les CSV sauvegardés. |
| Non-régression | Référence E12 de 56 tests. **60 tests réussis** avec quatre nouveaux scénarios couvrant la préparation fictive, l’authentification, la configuration distante simulée et le refus d’un poids fictif corrompu. |
| Intégrité | Contrôle avant/après des 90 fichiers critiques du snapshot, incluant CSV, Parquet, partitions, poids, manifestes, reçus et rapports E09 de validation et de test. Aucune nouvelle mesure sur le test réservé. |

Les deux empreintes SHA-256 des poids sont `db41ba282ced8445ab3f7a4a38740b423a402c50c104768cc1ac50f19c9966f6` (global) et `364cc531c7e801ebf0c6126f09699ead1e3c7e8454b25a03795c0e54b6f1558c` (aspects). Le manifeste actif a pour empreinte `18dd36524c182fd4403ef611805400ef8a7728cb0dbd39013fda56d98b2c22bf`. L’inventaire local précise destination, chemin relatif, taille, hash et état de revue de chaque fichier préparé.

## Confidentialité et décision à prendre

**144 151 combinaisons** de date, organisme, région et canaux désignent une seule expérience. **169 700 avis** appartiennent à des groupes de moins de cinq selon ces dimensions. Le calcul porte déjà sur quatre dimensions seulement. Les annotations et délais peuvent affiner un recoupement. Le risque subsiste même si le visiteur voit seulement les effectifs calculés après filtrage. La projection individuelle reste à examiner et ne doit pas être présentée comme anonyme. Avant accès public, faire valider cette granularité, retenir la démonstration fictive ou approuver une autre projection plus agrégée avec des résultats de filtrage différents. La revue des vocabulaires joblib reste également à faire.

## Fichiers et contrôles restants

- `deployment/backend/` et `deployment/frontend/` décrivent le point d’entrée, les paquets directs et l’exemple de configuration. Les pins proviennent de `constraints-windows.txt`. `requirements.txt` conserve le parcours complet avec moins de doublons. La configuration Windows de développement est conservée.
- `api/main.py` contrôle la clé côté serveur ; `app/api_client.py` configure HTTPS, clé et timeout côté Streamlit. `app/main.py` et `app/views/analyse.py` portent l’attribution et la consigne sur les données personnelles. `tests/test_deployment.py` couvre les nouveaux comportements.
- Le README renvoie au [guide manuel](deployment_v1.md). La source des données et la licence y sont référencées. La date de mise à jour de la copie réutilisée reste à confirmer avant publication.
- Le fonctionnement sous Linux peut être vérifié ultérieurement dans chaque racine avec Python 3.14, `python3.14 -m venv .venv`, `source .venv/bin/activate`, `python -m pip install -r requirements.txt` et `python -m pip check`. Pour un test ASGI local seulement, ajouter Uvicorn et lancer `python -m uvicorn main:app --host 127.0.0.1` avec une clé. Ne pas ajouter Uvicorn aux exigences serverless. Contrôler ensuite les trois pages et leur liaison HTTPS selon le guide.
- Les limites officielles et le mode de sélection des dépendances sont documentés dans le guide. Le bundle Linux construit par Vercel, ses quotas réels, la consommation mémoire sous charge, le démarrage distant, les permissions et la recette distante restent à vérifier par l’auteur. Aucun compte, projet, dépôt distant ou déploiement n’a été créé. Aucun commit, push, tag ni changement de branche.
