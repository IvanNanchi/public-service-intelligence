# Intégration FastAPI · Contrat et recette

La page Analyse NLP envoie une requête HTTP par soumission. Le serveur utilise les estimateurs déjà figés. La prédiction et son explication partagent la même sélection en mémoire. Le cache E10 tient compte du manifeste et des métadonnées des poids pour revalider une sélection remplacée. Les deux autres pages continuent à lire leurs fichiers locaux.

| Route | Réponse |
|---|---|
| `GET /health` | 200 avec `status: ok`, indépendamment des modèles |
| `GET /ready` | 200 avec `status: ready` et `model_version` si la sélection est utilisable, sinon 503 |
| `POST /predict` | Les six champs du contrat E10 : global_sentiment, aspects, model_version, models, scores et warnings |
| `POST /predict?explain=true` | Même résultat avec `explanation`, contenant classe, modèle, version, biais, score linéaire, somme reconstituée et termes signés. Si le modèle ne peut fournir cette explication, la valeur est nulle et un avertissement précise la limite |
| `GET /docs` et `GET /openapi.json` | Interface Swagger et schéma du service |

Le titre est facultatif et accepte `null`. La description est obligatoire après normalisation. La limite déclarée de 100 000 caractères **par champ** borne les chaînes acceptées. E10 tronque toujours le texte préparé à 20 000 caractères, séparateur compris. Les erreurs de saisie renvoient 422, les modèles indisponibles 503 et les erreurs internes de prédiction 500. Les réponses d’erreur sont génériques. Le code ne sauvegarde ni corps de requête ni témoignage.

Le client vérifie les champs, les états d’aspect, les cinq clés et les scores avec le même schéma que le serveur. Une valeur de probabilité manquante reste nulle. `PSI_API_URL` vaut par défaut `http://127.0.0.1:8000`, et `PSI_API_TIMEOUT` vaut 20 secondes. Une erreur HTTP, un délai dépassé ou une réponse illisible arrête l’affichage du résultat de cette soumission. La page affiche une consigne de démarrage en cas de panne réseau.

## Appel PowerShell

Démarrer les deux processus comme indiqué dans le [guide de reproduction](reproduction.md). Envoyer explicitement des octets UTF-8 préserve les accents, y compris sous Windows PowerShell. Le décodage explicite de la réponse évite les caractères mal affichés par certaines consoles.

```powershell
$body = @{
    title = "Difficulté à obtenir une réponse"
    description = "La conseillère a été aimable mais après trois semaines je n’ai toujours pas de réponse."
} | ConvertTo-Json
$r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/predict?explain=true' -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
$resultat = [Text.Encoding]::UTF8.GetString($r.RawContentStream.ToArray()) | ConvertFrom-Json
$resultat | Select-Object global_sentiment, model_version
```

Cette formulation donne **Négatif** avec la sélection E09. Le bouton Mixte utilise une formulation différente, avec « très aimable », et donne **Neutre**. Le contrôle porte sur l’égalité des sorties pour un texte identique.

## Résultats de recette

- Serveurs réels sous Windows, Uvicorn sur 127.0.0.1:8000 et Streamlit sur 127.0.0.1:8501. Les routes de disponibilité, la documentation et le POST avec accents répondent. La page NLP du navigateur affiche les résultats des trois exemples fictifs via HTTP.
- Arrêt du seul processus API. Une soumission affiche « Service de prédiction indisponible ». Le tableau de bord affiche toujours 176 384 avis et la comparaison affiche encore les résultats de validation. Après redémarrage, la soumission fonctionne à nouveau.
- Pour chaque exemple, comparaison des six classes affichées dans Streamlit avec les pipelines rechargés directement et contrôle de la version. Les 18 classes correspondent. Le test client HTTP et le moteur E10 ont également été comparés sur les modèles fictifs, les textes accentués et la troncature.
- `tests/test_api.py` contrôle les statuts, l’explication, les scores absents, la validation et la confidentialité des erreurs. `tests/test_api_client.py` couvre les erreurs HTTP, le JSON invalide et le timeout. AppTest simule le client pour ses tests isolés. La recette réelle emprunte le réseau local.
- Le serveur et le client utilisent des routes synchrones et un seul cache de modèles. La latence HTTP complète et la charge concurrente n’ont pas été mesurées. Le Swagger standard charge ses ressources d’interface depuis un CDN ; le schéma OpenAPI, les prédictions et Streamlit fonctionnent indépendamment de ce CDN.
