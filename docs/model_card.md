# Fiche modèle · Sélection quick E09

**Usage.** Aider une équipe qualité à choisir des témoignages à relire. Le service estime le ressenti déclaré et les cinq annotations historiques à partir du texte. Une décision administrative individuelle exige un autre processus et une appréciation humaine.

## Deux composants figés

Version `e09-d428f41ec33e`, run source `20261229T110115Z-d3eb24ac`. Le pipeline global contient un TF-IDF et une régression logistique multiclasse. Le pipeline d’aspects partage un second TF-IDF entre cinq régressions logistiques, une pour chaque dimension. Les deux fichiers joblib conservent leurs vectoriseurs, leurs poids et l’ordre des classes. Le manifeste conserve les empreintes des fichiers et des partitions.

- Le nettoyage commun préserve les accents et les négations, normalise les espaces et joint le titre et la description avec une ligne vide. À l’inférence, un récit dépassant 20 000 caractères préparés conserve son début et sa fin.
- Les deux vectoriseurs utilisent des unigrammes et des bigrammes, un minimum de trois documents et au plus 50 000 caractéristiques. Les lettres isolées sont admises. Le vocabulaire et les poids IDF sont appris uniquement sur le train.
- Les estimateurs rechargés utilisent `C=1`, `class_weight="balanced"`, `max_iter=500` et la graine 42. Les poids de classes sont calculés pendant l’ajustement sur le train.
- Global, par indice croissant : Négatif, Neutre, Positif. Aspects, dans l’ordre : Accessibilité, Information, Relation, Réactivité, Simplicité. Les quatre indices par aspect correspondent à non identifié, négatif, neutre, positif.

Les textes identiques après harmonisation de la casse et des espaces appartiennent au même groupe. Les 176 363 groupes ne chevauchent pas les partitions. Les partitions complètes contiennent 141 109, 17 637 et 17 638 avis. Le protocole quick utilise 16 000 avis d’entraînement, 2 000 de validation et 2 000 de test. La sélection sur validation maximise d’abord le F1 macro global. Pour les aspects, le seul candidat appris a été comparé à la référence « toujours non renseigné ».

## Ressenti global

| Classe | Validation P / R / F1 | Effectif | Test P / R / F1 | Effectif |
|---|---|---:|---|---:|
| Négatif | 0,922 / 0,916 / 0,919 | 1 375 | 0,925 / 0,895 / 0,909 | 1 413 |
| Neutre | 0,226 / 0,246 / 0,236 | 126 | 0,206 / 0,278 / 0,236 | 133 |
| Positif | 0,885 / 0,880 / 0,882 | 499 | 0,859 / 0,857 / 0,858 | 454 |

P désigne la précision et R le rappel. L’accuracy est de 86,50 % en validation et 84,50 % sur le test. Le F1 macro passe de 0,6791 à 0,6678. Sur le test, le modèle retrouve seulement 37 des 133 neutres.

| Classe réelle | Validation, prédits Négatif / Neutre / Positif | Test, prédits Négatif / Neutre / Positif |
|---|---|---|
| Négatif | 1 260 / 79 / 36 | 1 264 / 106 / 43 |
| Neutre | 74 / 31 / 21 | 75 / 37 / 21 |
| Positif | 33 / 27 / 439 | 28 / 37 / 389 |

## Aspects

| Aspect | Annotés validation / test | F1 macro de polarité validation / test |
|---|---|---|
| Accessibilité | 1 421 / 1 428 | 0,6131 / 0,6103 |
| Information | 704 / 727 | 0,6553 / 0,5545 |
| Relation | 267 / 260 | 0,6114 / 0,5264 |
| Réactivité | 612 / 608 | 0,5474 / 0,5130 |
| Simplicité | 1 239 / 1 256 | 0,5865 / 0,6316 |
| Moyenne des cinq aspects | | **0,6028 / 0,5672** |

La détection compare annotation présente ou manquante. La polarité porte sur les avis effectivement annotés et pénalise les omissions. Les matrices à quatre états, les matrices de détection et celles de polarité avec une colonne pour les omissions restent dans les sous-dossiers validation et test du run E09. [Rapport des aspects](bilan_E08.md) · [Décision et coûts comparés](bilan_E09.md)

## Coût et interprétation

Le pipeline global occupe 1 724 168 octets. En E09, la médiane de sept inférences unitaires après préchauffage était de **2,59 ms** sur CPU Intel x64 famille 6 modèle 158. La mesure exclut le chargement, l’appel HTTP, les cinq aspects et l’explication. La latence de la chaîne complète n’a pas été chronométrée.

Les probabilités sont des estimations dont la calibration n’a pas été vérifiée. Le signe d’une contribution TF-IDF × coefficient indique son effet sur le score linéaire de la classe globale. Le biais et tous les termes actifs restituent ce score. Une sortie `non_identifie` prédit une annotation manquante. Les résultats restent sensibles au déséquilibre, aux petits effectifs, aux paraphrases et aux changements d’export. Le test E09 a été lu une seule fois pour l’évaluation initiale. Les chiffres ci-dessus proviennent des rapports sauvegardés.
