# E11 · Recette du MVP Streamlit

Les trois pages fonctionnent en local. Le tableau de bord utilise les annotations historiques, l’analyse fait appel à la sélection E09 et la comparaison relit les rapports sauvegardés. La navigation s’ouvre sur le tableau de bord. Le lancement ne nécessite ni entraînement ni accès réseau externe.

## Tableau de bord · export réel

Le Parquet couvre les publications du 22 mars 2019 au 24 décembre 2026. La lecture se limite aux colonnes nécessaires aux agrégats. Les résultats suivants ont été contrôlés dans l’application et sur le corpus.

| Contrôle | Résultat |
|---|---:|
| Expériences distinctes | 176 384 |
| Ressentis négatifs | 122 875 sur 176 384 (69,66 %) |
| Ressentis positifs / neutres | 41 242 / 12 267 |
| Première réponse datée | 148 137 sur 176 384 (83,99 %) |
| Délai médian sur 148 137 délais valides | 3 jours calendaires |
| Expériences multicanales | 72 826 |
| Téléphone, seul ou combiné | 49 776 |
| Île-de-France, région de l’usager | 37 439 |
| Intersection Île-de-France et Téléphone | 11 660 |
| Octobre et novembre 2026, bornes incluses | 6 516 |

Les comptes des filtres ont été comparés à une sélection indépendante des identifiants dans le Parquet. La période de deux mois affiche « Période insuffisante » pour la comparaison trimestrielle.

**Lecture métier.** L’Accessibilité concentre le plus grand volume de mentions négatives (85 860 sur 123 896 annotations). La Réactivité présente la proportion négative la plus élevée (43 428 sur 53 301, soit 81,48 %). Le premier critère indique combien de mentions examiner, le second donne leur fréquence parmi les avis qui renseignent l’aspect. Les annotations manquantes et la couverture sont affichées à côté de ces chiffres.

## Analyse NLP · modèles réels et récit fictif

Le bouton « Mixte » remplit le titre « Difficulté à obtenir une réponse » et un récit sur un accueil aimable suivi d’une longue attente. Les six sorties affichées ont été comparées à un appel direct à `predict_experience` avec la même saisie. Le ressenti est **Neutre**, Relation est **Positif**, Réactivité est **Négatif**. Accessibilité, Information et Simplicité portent le libellé **Aspect non identifié**.

La version utilisée est `e09-d428f41ec33e`. La page affiche les probabilités disponibles, l’avertissement de calibration et les contributions signées au score de la classe globale. Le formulaire ne sauvegarde aucun récit sur disque. Un autre exemple ou un changement de page efface le résultat affiché. Une nouvelle soumission relit la sélection active via E10.

## Comparaison · rapports réels

Les contrôles ont utilisé les rapports du run E09, les archives d’apprentissage et les rapports E08. Le tableau des performances globales a été comparé directement à la colonne `f1_macro` de chaque `metrics.csv`. Les cinq modèles apparaissent sur la validation quick. Seule la logistique figure dans le tableau global du test.

| Mesure quick | Validation · 2 000 avis | Test · 2 000 avis |
|---|---:|---:|
| Accuracy globale | 86,50 % | 84,50 % |
| F1 macro global | 0,6791 | 0,6678 |
| Neutres retrouvés | 31 sur 126 | 37 sur 133 |
| Précision neutre | 22,63 % | 20,56 % |
| F1 macro moyen de polarité sur les cinq aspects | 0,6028 | 0,5672 |

La matrice globale se lit par ligne de vérité terrain. La normalisation laisse vide une ligne sans observations. Les trois vues des aspects séparent classification sur quatre états, détection et polarité des avis annotés. Les durées d’entraînement archivées concernent le run de la famille entière. Le test présente uniquement les mesures déjà enregistrées.

## Contrôles fonctionnels

La suite existante comptait 38 tests réussis au début de l’intervention. La suite finale compte **41 tests réussis**, dont trois scénarios AppTest pour E11.

- **Navigation et affichage réel.** Serveur Streamlit démarré sur la boucle locale. Parcours des trois pages dans Chrome aux dimensions 1 440 × 900 et 390 × 844. Les colonnes se replient sur mobile et la largeur du document reste égale à celle de la fenêtre sur les six vues. Les captures de revue, temporaires, portent sur des agrégats ou le formulaire vierge.
- **Cas fictifs.** AppTest utilise des fichiers temporaires pour contrôler la navigation, les filtres, la réinitialisation, la sélection vide, la région manquante, l’absence de délai, les dates en cours de saisie et un rapport partiel. Un service simulé vérifie l’appel unique après soumission, le titre vide, la propagation de l’avertissement de troncature et l’affichage en l’absence de probabilités. Le comportement réel de troncature reste testé par E10. La description vide et le manifeste absent passent par le service réel dans le bac à sable.
- **Intégrité.** Les empreintes SHA-256 du Parquet nettoyé, des partitions, du manifeste actif, des deux pipelines et des deux journaux du test ont été relevées avant et après intégration. Les 35 CSV du test ont également été contrôlés de part et d’autre du dernier parcours de recette. Aucun nouvel accès d’évaluation n’a été déclenché.

## Fichiers et reproduction

L’entrée est `app/main.py`. Les pages sont `app/views/dashboard.py`, `analyse.py` et `comparaison.py`. Les lectures en cache et libellés communs se trouvent dans `app/commun.py`, le thème dans `.streamlit/config.toml`. Les filtres et la couverture temporelle sont gérés dans `src/psi/kpi.py`. Le README contient la commande de démarrage. Les contrôles d’interface sont dans `tests/test_app_pages.py`.

Depuis la racine, avec l’environnement existant sous PowerShell :

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app/main.py
```

Dans un second terminal avec le même environnement :

```powershell
$recette = Join-Path $env:TEMP ('psi-e11-pytest-' + [guid]::NewGuid())
python -m pytest -q -p no:cacheprovider --basetemp $recette
```

Streamlit et Plotly étaient déjà installés via la section application de `requirements.txt`. Sous Windows, AppTest a besoin des sockets de boucle locale. Le répertoire temporaire neuf évite une erreur de droits sur le cache pytest partagé dans l’environnement de recette.

**Verdict E12.** Le MVP local est prêt pour la démonstration et la poursuite du projet. Les trois pages dépendent de fichiers différents et précisent les sources manquantes. La faible reconnaissance du neutre, la calibration inconnue et la sélection des témoignages publiés restent des limites pour l’usage métier.
