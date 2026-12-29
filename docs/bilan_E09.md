# E09 · Sélection des modèles et évaluation indépendante

La paire figée associe la régression logistique TF-IDF pour le ressenti global et cinq régressions logistiques partageant un TF-IDF pour les aspects. La sélection porte sur le mode quick, entraîné sur 16 000 expériences. Son manifeste actif est `artifacts/manifest.json`, sa version `e09-d428f41ec33e`. Les deux composants proviennent du run classique `20261229T110115Z-d3eb24ac`.

## Décision sur validation

Les cinq candidats globaux ont été comparés sur les mêmes 2 000 avis, dont 126 neutres. Les empreintes des identifiants ordonnés du train et de la validation concordent avec les rapports d’apprentissage. Les trois pipelines classiques ont reproduit leur matrice de confusion. Pour les deux réseaux, les mesures ont été vérifiées à partir des matrices archivées, avec contrôle des effectifs réels par classe. La latence a été mesurée à nouveau pour chaque modèle chargé, sur le même avis de validation, avec un préchauffage puis sept inférences unitaires sur CPU Intel x64 famille 6 modèle 158. Cette médiane dépend de la longueur du texte et de la charge de la machine.

| Modèle | Accuracy | F1 macro | Rappel neutre | Latence médiane (ms) | Artefact (octets) | Durée du run source (s) |
|---|---:|---:|---:|---:|---:|---:|
| Majoritaire | 68,75 % | 0,2716 | 0,00 % | 0,09 | 433 | 50,59 |
| Logistique | 86,50 % | **0,6791** | 24,60 % | 2,59 | 1 724 168 | 50,59 |
| SVM | 89,40 % | 0,6497 | 7,14 % | 1,08 | 1 709 666 | 50,59 |
| BiLSTM | 80,00 % | 0,6469 | 37,30 % | 2,09 | 4 352 113 | 2 269,32 |
| CamemBERT tête seule | 77,05 % | 0,6399 | 42,86 % | 266,48 | 445 754 630 | 5 172,12 |

Les 50,59 secondes correspondent à l’ensemble du run classique. Les temps proviennent d’E05–E07. Le chronométrage E09 exclut le chargement des poids et commence avec le texte déjà préparé.

**Choix global.** La logistique maximise le F1 macro. Parmi ses 95 avis neutres manqués, 74 sont classés négatifs et 21 positifs. Elle émet aussi 106 faux positifs neutres (79 avis négatifs et 27 positifs). Le BiLSTM retrouve 47 neutres et produit 247 faux positifs neutres. CamemBERT en retrouve 54 et en produit 309. Le gain de rappel des réseaux augmente donc le nombre d’avis envoyés à tort vers la classe neutre.

**Choix des aspects.** Le seul candidat appris à cinq sorties atteint 0,6028 de F1 macro moyen de polarité. La référence « toujours non renseigné » obtient zéro sur chaque aspect annoté. Le composant retenu inclut le vectoriseur et les cinq classifieurs vérifiés en E08. Les cinq colonnes suivent `config.ASPECTS`. La classe 0 indique une annotation manquante. Les matrices de polarité conservent les omissions parmi les erreurs.

## Test final clos

Le découpage réserve 17 638 avis au test. Le protocole quick en sélectionne 2 000, une seule fois, selon la même règle déterministe de tri par empreinte que pour le train et la validation. Le manifeste conserve les classes, la préparation, les chemins relatifs, les empreintes des fichiers et des échantillons, les versions et la graine 42. Les deux pipelines ont été rechargés et contrôlés sur un exemple fictif avant l’enregistrement de l’accès. Aucun réglage après l’accès.

| Mesure du ressenti global | Validation (2 000) | Test (2 000) |
|---|---:|---:|
| Accuracy | 86,50 % | 84,50 % |
| F1 macro | 0,6791 | 0,6678 |
| Neutres retrouvés | 31 / 126 | 37 / 133 |
| Précision neutre | 22,63 % | 20,56 % |

Le F1 macro global recule de 0,0112. Sur le test, le F1 vaut 0,9094 pour le négatif, 0,2364 pour le neutre et 0,8578 pour le positif. Le ressenti neutre reste la principale difficulté.

| Aspect | Annotés validation / test | F1 de polarité validation | F1 de polarité test |
|---|---:|---:|---:|
| Accessibilité | 1 421 / 1 428 | 0,6131 | 0,6103 |
| Information | 704 / 727 | 0,6553 | 0,5545 |
| Relation | 267 / 260 | 0,6114 | 0,5264 |
| Réactivité | 612 / 608 | 0,5474 | 0,5130 |
| Simplicité | 1 239 / 1 256 | 0,5865 | 0,6316 |
| Moyenne non pondérée | | 0,6028 | 0,5672 |

La baisse est particulièrement visible pour Information et Relation. Les effectifs annotés diffèrent fortement selon l’aspect. Ces résultats portent sur deux échantillons de témoignages publiés et sur leurs annotations historiques.

## Vérification et consultation

Avant l’intervention, les 21 tests existants passaient. Sept contrôles E09 sur données synthétiques portent sur le manifeste, la production des deux rapports, le second accès, le mode incompatible, le modèle absent, la sélection vide et l’interruption. La suite complète compte 28 tests réussis.

Les rapports sont dans `reports/quick/e09-d428f41ec33e/validation/` et `test/`. Chaque dossier contient les scores globaux, les mesures par classe, les matrices et les trois vues des aspects. Le journal d’accès et le reçu de succès se trouvent dans `reports/e09_acces_test.json` et `reports/e09_succes_test.json`. Le verrou est commun aux versions. Le notebook 09 relit uniquement les rapports agrégés.

Commandes de l’exécution initiale depuis la racine :

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m psi.evaluate selection --classic 20261229T110115Z-d3eb24ac --bilstm 20261229T110324Z-6ae33248 --camembert 20261229T110816Z-c59e4fd4
.\.venv\Scripts\python.exe -m psi.evaluate test
```

Pour consulter les résultats, ouvrir `notebooks/09_evaluation.ipynb`. La sélection et le test sont terminés ; les journaux et le manifeste versionné doivent être conservés.
