# Bilan E08 à E10 · De l’évaluation à la prédiction locale

La version `e09-d428f41ec33e` associe une régression logistique TF-IDF pour le ressenti global à cinq régressions logistiques pour les aspects. Les deux pipelines proviennent du run quick `20261229T110115Z-d3eb24ac`, entraîné sur 16 000 avis. Chaque pipeline contient son vectoriseur. Le service E10 les recharge depuis le manifeste local.

## Résultats mesurés en E08 et E09

La validation et le test quick portent chacun sur 2 000 avis distincts. La partition de test complète réserve 17 638 avis. Les mesures de test ci-dessous proviennent de l’évaluation unique réalisée en E09.

| Ressenti global | Validation | Test |
|---|---:|---:|
| Accuracy | 86,50 % | 84,50 % |
| F1 macro | 0,6791 | 0,6678 |
| Neutres retrouvés | 31 / 126 | 37 / 133 |
| Précision sur les prédictions neutres | 22,63 % | 20,56 % |

La logistique obtient le meilleur F1 macro de validation des cinq candidats. Parmi les 95 neutres manqués, elle classe 74 avis comme négatifs et 21 comme positifs. Elle produit 106 faux positifs neutres, contre 247 pour le BiLSTM et 309 pour CamemBERT. Une prédiction neutre demande donc une lecture attentive, surtout pour les récits mixtes.

| Aspect | Annotations manquées en validation | Rappel de détection en validation | F1 de polarité en validation | F1 de polarité en test |
|---|---:|---:|---:|---:|
| Accessibilité | 313 | 77,97 % | 0,6131 | 0,6103 |
| Information | 204 | 71,02 % | 0,6553 | 0,5545 |
| Relation | 58 | 78,28 % | 0,6114 | 0,5264 |
| Réactivité | 131 | 78,59 % | 0,5474 | 0,5130 |
| Simplicité | 265 | 78,61 % | 0,5865 | 0,6316 |
| Moyenne non pondérée | | | 0,6028 | 0,5672 |

Le F1 de polarité inclut les annotations manquées parmi les erreurs. La référence qui répond toujours « non renseigné » obtient zéro sur les cinq aspects. En validation, Relation compte 267 annotations, contre 1 421 pour Accessibilité. Leurs rappels de détection proches reposent donc sur des effectifs très différents. Les matrices et l’analyse des erreurs figurent dans les [résultats E08](bilan_E08.md) et le [détail de la sélection E09](bilan_E09.md).

## Appel utilisable dans Streamlit

```python
from psi.inference import predict_experience

resultat = predict_experience(
    title="Difficulté à obtenir une réponse",
    description="La conseillère a été très aimable, mais après trois semaines je n’ai toujours pas de réponse.",
)
print(resultat)
```

Sur cet exemple fictif, le notebook exécuté avec la sélection réelle obtient **Neutre**, **positif** pour Relation, **negatif** pour Réactivité et **non_identifie** pour Accessibilité, Information et Simplicité. Le terme « mais » augmente de 0,2031 le score linéaire de la classe neutre. Le biais vaut −0,3699. La somme du biais et des contributions de tous les termes actifs restitue le score du modèle, 0,2339323757473345. L’explication concerne uniquement le ressenti global.

| Champ JSON | Contenu |
|---|---|
| `global_sentiment` | Négatif, Neutre ou Positif |
| `aspects` | Dans l’ordre, accessibility, information, relationship, responsiveness et simplicity. États possibles définis par `config.ASPECT_STATES` |
| `model_version` | Version du manifeste chargé |
| `models` | Familles effectives des classifieurs global et aspects |
| `scores` | Probabilité attribuée à chaque classe prédite lorsque disponible, sinon `null` pour la sortie concernée. La calibration reste à évaluer |
| `warnings` | Avertissements de calibration et de troncature éventuelle |

Le titre accepte `None`. Une description vide après nettoyage déclenche `InputError`. Au-delà de 20 000 caractères, le service conserve le début et la fin. Un échec de chargement ou une incompatibilité déclenche `ModelUnavailable`. Le paramètre facultatif `manifest_path` désigne un manifeste local de confiance. Le cache conserve les modèles et se renouvelle lorsque le chemin ou le contenu du manifeste change. Le service ne conserve pas les saisies. L’état `non_identifie` correspond à une annotation prédite comme non renseignée.

## Contrôles E10

La suite complète passe de 28 à 38 tests réussis. Sur les trois récits du notebook, un contrôle supplémentaire avec les artefacts réels retrouve les 18 sorties du service par chargement direct (trois ressentis et quinze annotations).

Les tests utilisent des pipelines et des données fictifs dans un répertoire temporaire. Ils comparent le ressenti et les cinq aspects au chargement direct après suppression des fichiers de données fictifs. Ils couvrent également la répétabilité, les accents et négations, les entrées vides, la troncature, les mots inconnus, le JSON, les changements de manifeste, les erreurs de chargement, le SVM sans probabilité et la reconstruction du score. Le notebook recharge les modèles réels et utilise exclusivement trois récits inventés. Leurs ressentis obtenus sont respectivement Positif, Négatif et Neutre.

Commandes PowerShell depuis la racine du dépôt avec l’environnement du projet installé.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
$env:PATH = (Resolve-Path .venv/Scripts).Path + ';' + $env:PATH
$env:JUPYTER_PATH = (Resolve-Path .venv/share/jupyter).Path
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/06_explications.ipynb
```

**Verdict E11.** Le service est prêt pour son intégration locale dans Streamlit avec le manifeste et les deux artefacts installés. L’interface pourra afficher séparément le ressenti, les cinq annotations et les avertissements. Le faible rappel des neutres et l’absence de mesure de calibration limitent l’interprétation des scores.
