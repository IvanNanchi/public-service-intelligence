# Présenter le projet en trois minutes

Ouvrir les trois pages avec le manifeste réel et vérifier que `/ready` renvoie `e09-d428f41ec33e`. Utiliser le bouton **Mixte** pour la démonstration NLP.

| Temps | Action et propos |
|---|---|
| 0:00–0:30 | « Un avis peut remercier un agent et déplorer trois semaines d’attente. Comment aider un responsable qualité à décider quoi relire ? » Présenter les expériences publiées sur Services Publics+ et le périmètre de 176 384 avis. |
| 0:30–1:15 | Sur le tableau de bord, montrer les 85 860 mentions négatives d’Accessibilité et les 81,48 % de négatif parmi les annotations de Réactivité. Expliquer les deux dénominateurs. Filtrer sur Téléphone pour retrouver 49 776 avis, y compris les multicanaux. Réinitialiser. |
| 1:15–2:00 | Ouvrir Analyse NLP, choisir Mixte et soumettre. Le serveur local renvoie Neutre au global, Relation positive et Réactivité négative. Accessibilité, Information et Simplicité sont non identifiés. Sur le graphique, suivre un terme favorable et un terme défavorable au score neutre. Seule la somme de toutes les contributions et du biais restitue le score. |
| 2:00–2:45 | Comparer les cinq familles sur la validation quick. Le SVM a la meilleure accuracy (89,40 %), mais retrouve 9 neutres sur 126. La logistique en retrouve 31 et atteint le meilleur F1 macro (0,6791). Passer au test déjà enregistré : F1 macro 0,6678 sur 2 000 avis. Ouvrir la matrice normalisée, puis les aspects. |
| 2:45–3:00 | Conclure sur le rôle de la lecture humaine. La logistique retrouve 37 neutres sur 133 au test. Une suite possible serait de travailler sur cette classe, avec une nouvelle validation et un protocole indépendant avant toute nouvelle mesure finale. |

## Cinq questions d’entretien

1. **Comment avez-vous évité les fuites ?** Les textes identiques après harmonisation restent dans une même partition. Le vocabulaire, les fréquences IDF et les poids de classes sont appris sur le train. La sélection utilise la validation.
2. **Que représente le TF-IDF ?** Un poids de terme relatif au document et à sa fréquence dans le corpus d’apprentissage. Les bigrammes conservent certaines expressions, dont des négations. Le produit par le coefficient de la classe fournit une contribution locale lisible.
3. **Pourquoi essayer un BiLSTM ?** Ses deux sens de lecture exploitent le contexte séquentiel. Sur cette validation il retrouve davantage de neutres, mais produit aussi davantage de faux positifs neutres. Son F1 macro est de 0,6469.
4. **Pourquoi utiliser le F1 macro ?** Chaque classe contribue autant à la moyenne, même si les avis négatifs dominent le corpus. Une hausse d’accuracy peut masquer des pertes sur le neutre.
5. **Comment distinguer détection et polarité ?** La détection porte sur la présence d’une annotation. La polarité porte sur les avis réellement annotés. Un avis annoté que le modèle classe comme non identifié est une omission et compte comme erreur.

## Trois missions pour le CV

- Construction d’un pipeline de préparation et de contrôle qualité sur 176 384 expériences Services Publics+, avec déduplication et partitionnement par groupes de texte.
- Évaluation comparative de cinq approches classiques et neuronales sur 2 000 avis de validation ; sélection d’une logistique TF-IDF atteignant un F1 macro de 0,6678 sur 2 000 avis de test.
- Développement d’un tableau de bord Streamlit de priorisation des difficultés et d’un service FastAPI local de prédiction du ressenti et de cinq aspects, avec explication du score global.
