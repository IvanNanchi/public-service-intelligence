# E08 · Évaluation des annotations par aspect

Sur les 2 000 avis de validation quick, les cinq régressions logistiques atteignent un **F1 macro moyen de polarité de 0,6028**. Chaque aspect pèse autant dans cette moyenne. Pour chaque aspect, seules les polarités présentes dans les annotations contribuent au F1 macro. Prédire zéro sur un avis annoté compte comme une erreur.

| Aspect | Annotés | Accuracy sur 4 états | Rappel de détection | Omissions | Faux positifs | F1 macro de polarité |
|---|---:|---:|---:|---:|---:|---:|
| Accessibilité | 1 421 | 63,85 % | 77,97 % | 313 | 309 | 0,6131 |
| Information | 704 | 61,35 % | 71,02 % | 204 | 542 | 0,6553 |
| Relation | 267 | 87,10 % | 78,28 % | 58 | 186 | 0,6114 |
| Réactivité | 612 | 77,00 % | 78,59 % | 131 | 310 | 0,5474 |
| Simplicité | 1 239 | 63,00 % | 78,61 % | 265 | 361 | 0,5865 |

### Lecture des résultats

La référence qui répond toujours « non renseigné » manque toutes les annotations. Son rappel de détection et son F1 de polarité sont nuls pour les cinq aspects. Elle obtient pourtant 86,65 % de bonnes réponses sur les quatre états de Relation, car seuls 267 avis sur 2 000 renseignent cet aspect. Les 87,10 % du modèle masquent donc deux faits importants : il retrouve 209 annotations et en propose 186 supplémentaires. Pour l’Accessibilité, il en retrouve 1 108 et en propose 309 supplémentaires. Une annotation historique manquante laisse ouverte la question de la présence du sujet dans le texte.

Les états neutres restent difficiles. Pour Relation, une seule des huit annotations neutres est correctement classée. Pour Accessibilité, huit sur 51 le sont. Pour Réactivité, aucune des seize annotations neutres n’est retrouvée. Les rapports signalent les supports inférieurs à 30, les classes absentes et les mesures indéfinies (cases vides). La référence et le modèle ont chacun quinze lignes de synthèse.

### Contrôle local des erreurs

Les vingt premières erreurs de chaque aspect ont été examinées dans l’ordre fixe de validation. Les colonnes ci-dessous classent les écarts entre l’annotation historique et la prédiction. Elles ne permettent pas d’attribuer une cause aux erreurs.

| Aspect | Omissions | Faux positifs | Mauvaise polarité |
|---|---:|---:|---:|
| Accessibilité | 13 | 3 | 4 |
| Information | 7 | 12 | 1 |
| Relation | 7 | 11 | 2 |
| Réactivité | 3 | 15 | 2 |
| Simplicité | 9 | 8 | 3 |

### Traçabilité et reproduction

Le seul candidat quick à cinq sorties disponible est le pipeline TF-IDF et cinq régressions de l’exécution `20261229T110115Z-d3eb24ac`. La vectorisation et la pondération des classes avaient été ajustées sur le train en E05. E08 recharge le pipeline avec son prétraitement. Les identifiants des partitions couvrent les expériences admissibles, chaque groupe appartient à une seule partition et les échantillons ordonnés correspondent aux empreintes E05. Les prédictions sont faites dans l’ordre exact du tableau des cibles. Le contrôle de couverture du corpus lit seulement la colonne identifiant. Aucune prédiction sur le test.

Depuis la racine dans PowerShell :

```powershell
.\.venv\Scripts\python.exe -m psi.aspects --run-id 20261229T110115Z-d3eb24ac
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/08_aspects.ipynb
```

La commande affiche un nouveau sous-dossier de `reports/quick/20261229T110115Z-d3eb24ac/e08/`. Il contient `aspect_metrics.csv`, `aspect_class_metrics.csv`, les matrices brutes et normalisées par ligne et `inspection.csv`. Le notebook relit les agrégats. Les 18 tests préexistants passent avant modification. Les tests E08 utilisent des valeurs fictives pour contrôler notamment les omissions, les sorties nulles, les classes absentes et les entrées vides. Les scores du tableau proviennent du modèle réel.
