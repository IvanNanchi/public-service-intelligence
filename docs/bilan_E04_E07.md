# Bilan E04 à E07 · Classification des témoignages Services Publics+

## Décision pour E08

Sur les mêmes 2 000 avis de validation, la régression logistique TF-IDF obtient le meilleur F1 macro du ressenti global (0,6791). Elle retrouve 31 des 126 avis neutres. La tête CamemBERT gelée en retrouve 54, au prix de davantage de confusions entre négatif et neutre. La logistique constitue la référence globale à conserver pour E08. Les résultats décrivent les contributions publiées dans cet export.

Le passage à E08 est justifié pour **évaluer les cinq sorties d’aspects**. Le modèle de référence produit une matrice de 2 000 lignes et 5 colonnes après rechargement. Sa qualité par aspect reste à mesurer. La partition de test reste réservée à E09.

## Corpus, cibles et contrôle des fuites

Le contrôle indépendant retrouve les 176 384 expériences uniques, les 18 colonnes, les 122 875 ressentis négatifs, 12 267 neutres, 41 242 positifs et 72 826 expériences avec plusieurs canaux distincts.

- Seuls le titre et la description entrent dans les modèles. La préparation commune conserve les accents, la ponctuation, la négation et la casse. Une entrée comprenant les deux champs les sépare par deux sauts de ligne. Aucune entrée entièrement vide dans l’export.
- Le couple brut titre-description présente 11 lignes supplémentaires identiques. Après préparation du texte, on en compte 21. Le regroupement par SHA-256 du texte à casse et espaces harmonisés donne 176 363 groupes. Les 13 groupes à annotations divergentes concernent les aspects. Aucun groupe ne présente deux ressentis globaux distincts.
- Deux tirages par groupes avec la graine 42 donnent 141 109 expériences de train, 17 637 de validation et 17 638 de test. Les identifiants sont uniques, les partitions couvrent les entrées admissibles et le nombre de groupes partagés est nul. Le découpage est identique après permutation des lignes.
- Les trois classes globales et les quatre états de chacun des cinq aspects sont présents dans chaque partition au contrôle initial. L’état 0 d’un aspect signifie « non renseigné ». Le vocabulaire, les fréquences, les longueurs de référence et les poids de classes sont appris sur le train. Les échantillons smoke et quick sont sélectionnés par empreinte de l’identifiant à l’intérieur de chaque partition.
- Sur le train, la longueur médiane est de 74 mots et le 95ᵉ percentile de 243 mots, selon le découpage par espaces. Parmi les bigrammes du lexique métier publiable, « toujours pas » compte 9 941 occurrences et « aucune réponse » 5 675. Les tokens du BiLSTM distinguent aussi la ponctuation, ce qui explique une longueur de référence différente.

Le contrôle par groupes protège contre les textes identiques après harmonisation. Des paraphrases, plusieurs récits d’un même événement et les changements de pratiques de publication peuvent encore influencer les scores.

## Validation du ressenti global

**Smoke** utilise 600 expériences de train et 100 de validation, dont 6 neutres. Les valeurs servent au contrôle de fonctionnement.

| Modèle exécuté | Accuracy | F1 macro | Rappel neutre |
|---|---:|---:|---:|
| Majoritaire | 0,690 | 0,2722 | 0,000 |
| Logistique TF-IDF | 0,850 | 0,5598 | 0,000 |
| SVM linéaire TF-IDF | 0,830 | 0,5363 | 0,000 |
| BiLSTM | 0,570 | 0,3860 | 0,000 |
| CamemBERT, tête seule | 0,680 | 0,4551 | 0,000 |

**Quick** utilise 16 000 expériences de train et 2 000 de validation, dont 126 neutres. Les familles partagent les mêmes empreintes de train et de validation.

| Modèle exécuté | Accuracy | F1 macro | Rappel neutre | Neutres retrouvés |
|---|---:|---:|---:|---:|
| Majoritaire | 0,6875 | 0,2716 | 0,0000 | 0 / 126 |
| Logistique TF-IDF | 0,8650 | **0,6791** | 0,2460 | 31 / 126 |
| SVM linéaire TF-IDF | **0,8940** | 0,6497 | 0,0714 | 9 / 126 |
| BiLSTM | 0,8000 | 0,6469 | 0,3730 | 47 / 126 |
| CamemBERT, tête seule | 0,7705 | 0,6399 | **0,4286** | 54 / 126 |

### E05 · Modèles classiques

Les modèles partagent une vectorisation creuse en unigrammes et bigrammes. Le vocabulaire compte 39 953 termes en smoke et atteint le plafond de 50 000 en quick. Le minimum de fréquence documentaire passe de 1 à 3. La pondération équilibrée des classes s’applique aux modèles linéaires.

| F1 macro quick | C = 0,3 | C = 1 | C = 3 |
|---|---:|---:|---:|
| Logistique | 0,6752 | **0,6791** | 0,6691 |
| SVM | 0,6471 | **0,6497** | 0,6395 |

La référence majoritaire illustre l’effet du déséquilibre. Le SVM obtient la meilleure accuracy mais manque 117 avis neutres sur 126. Sa marge est un score de décision. Les mesures par classe, les matrices de confusion et les coefficients filtrés par lexique métier figurent dans le notebook 05 et les rapports JSON. Aucun avertissement de convergence enregistré pour ces ajustements.

Pour les aspects, cinq régressions logistiques partagent le TF-IDF et utilisent C = 1. Les quatre états sont présents dans les deux trains. La relation neutre compte seulement 2 exemples en smoke et 82 en quick. La forme de sortie et l’identité des prédictions après rechargement sont vérifiées dans les deux modes.

### E06 · BiLSTM

Embedding de dimension 48, 32 unités par sens, dropout de 0,2, AdamW à 0,003, lots de 64 et norme maximale du gradient de 1. Les séquences utilisent un remplissage dynamique, deux indices réservés (PAD, UNK) et les longueurs réelles. Au-delà du plafond de 256 tokens, le modèle conserve le début et la fin. En quick, cela concerne 8,24 % du train et 9,20 % de la validation.

Le contrôle sur 16 exemples atteint 16 bonnes réponses sur 16 dans les deux modes. Le modèle et l’optimiseur repartent de zéro pour l’entraînement principal. En quick, la meilleure époque est la cinquième. Deux époques supplémentaires sans gain déclenchent l’arrêt après la septième. Le fichier sauvegardé contient le vocabulaire, l’architecture et les meilleurs poids. La vérification de rechargement compare les prédictions sur toute la validation, sur CPU.

### E07 · CamemBERT

Le modèle public `almanach/camembert-base` a été téléchargé localement à la révision `a75967561c78f2aa81cc41045378d3b4ee25af9e`. La tête de classification est initialisée puis entraînée. Sur 110 624 259 paramètres, 592 899 sont entraînables. Le tokenizer conserve la casse et les accents. La longueur maximale est de 256 tokens, le remplissage est dynamique et les lots contiennent 8 exemples. L’encodeur gelé calcule une fois les représentations. La tête utilise AdamW à 0,001 et les poids de classes dérivés du train.

En quick, le F1 macro passe de 0,5495 à 0,6399 en deux époques. Le tokenizer, la configuration et les poids ont été relus localement. Les prédictions concordent sur le lot de vérification. Le test technique avec un petit modèle local contrôle également les formes des tenseurs, le masque, le gel et le dégel des paramètres.

**Ajustement intégral quick — non exécuté.** La machine dispose de PyTorch CPU et CUDA est indisponible. La commande consigne ce statut avant tout ajustement de poids. Le parcours prévu sur GPU utilise AdamW à 0,00002. Aucun score n’est attribué à cette méthode.

## Exécutions et coût

Durées mesurées pendant les lancements sur cette machine Windows Intel x64 (famille 6, modèle 158). Les durées portent sur les traitements chronométrés par famille, avec certaines exécutions concurrentes. Les artefacts comprennent le modèle et les éléments nécessaires à son rechargement. Les modèles classiques partagent le chronométrage de leur commande.

| Famille | Mode | Identifiant d’exécution | Statut | Secondes | Taille (Mio) |
|---|---|---|---|---:|---:|
| Classiques global + aspects | smoke | `20261229T110102Z-57eafaeb` | Exécuté | 7,10 | 4,72 |
| BiLSTM global | smoke | `20261229T110229Z-52409cc1` | Exécuté | 41,87 | 1,41 |
| CamemBERT tête | smoke | `20261229T110533Z-88a795d5` | Exécuté | 145,68 | 425,10 |
| Classiques global + aspects | quick | `20261229T110115Z-d3eb24ac` | Exécuté | 50,59 | 11,12 |
| BiLSTM global | quick | `20261229T110324Z-6ae33248` | Exécuté | 2 269,32 | 4,15 |
| CamemBERT tête | quick | `20261229T110816Z-c59e4fd4` | Exécuté | 5 172,12 | 425,10 |
| CamemBERT intégral | quick | `20261229T170807Z-7f1047b5` | Non exécuté, CPU | — | — |

Au démarrage, Transformers, SentencePiece et les poids publics étaient absents. L’installation dans le venv du projet et le téléchargement des seuls fichiers publics du modèle ont permis les deux entraînements réels de la tête. Les récits utilisés pour l’ajustement sont restés locaux.

## Reproduction

Depuis la racine, activer le venv et utiliser les dépendances de `requirements.txt`. Versions mesurées : Python 3.14.2, pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.10.0, joblib 1.6.0, PyTorch 2.16.0 CPU, Transformers 4.57.6 et SentencePiece 0.2.3. Les paramètres fixes et les classes sont dans `psi.config`.

```powershell
python -m psi.dataset
python -m psi.classic --mode smoke
python -m psi.bilstm --mode smoke --epochs 3
python -m psi.camembert --method head --mode smoke --epochs 1
python -m psi.classic --mode quick
python -m psi.bilstm --mode quick --epochs 8
python -m psi.camembert --method head --mode quick --epochs 2
python -m psi.camembert --method finetune --mode quick --epochs 2
python -m pytest -q
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/04_texte.ipynb notebooks/05_modeles.ipynb
```

Le découpage est conservé dans `data/processed/splits.parquet`. Une nouvelle exécution vérifie les partitions existantes et signale tout conflit. Les rapports d’entraînement sont classés sous `reports/<mode>/<run_id>/<famille>/resultats.json` et leurs artefacts sous `artifacts/<mode>/<run_id>/<famille>/`. Chaque lancement crée un nouvel identifiant. Les vocabulaires et les fichiers de modèles restent locaux. Les notebooks relisent les résultats agrégés.

Empreinte commune de validation smoke : `c85d0e2f4c12a7d3882ca40020f9510911135fd235216081555a79ebe5b7dfe5`. Empreinte commune quick : `51392ac15617ad03915f1e4097dcfe28544a5add44eb5b6b0d5cf38c0a93f438`.

**Validation technique.** 18 tests passent. Ils couvrent notamment les valeurs textuelles manquantes, les balises, les modalités inconnues, les partitions incompatibles, l’ordre de validation, l’exclusion du test, le vocabulaire ajusté sur train, les formes des tenseurs et le rechargement local. Les deux notebooks ont été exécutés à partir de noyaux neufs.

**Prérequis de E08.** Réutiliser les partitions et les sorties d’aspects du mode quick. Comparer les modèles sur les mêmes cinq colonnes, avec les effectifs par état et par aspect. Examiner en priorité les classes peu représentées, en particulier la relation neutre. Conserver la séparation entre absence d’annotation et neutralité. Les scores actuels sont des scores de sélection sur validation.
