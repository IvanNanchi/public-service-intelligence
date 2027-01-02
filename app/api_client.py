"""Une soumission du formulaire correspond à un seul appel HTTP local."""
import os
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from pydantic import ValidationError

from api.schemas import Prediction


class ErreurAPI(Exception):
    """Message à afficher à l’utilisateur."""


def predire(titre, description):
    url = os.getenv("PSI_API_URL", "http://127.0.0.1:8000").rstrip("/")
    cloud = Path(__file__).with_name(".psi-cloud").exists() or os.getenv("PSI_CLOUD") == "1"
    cle = os.getenv("PSI_API_KEY", "")
    try:
        adresse = urlsplit(url)
        if cloud and (adresse.scheme != "https" or not adresse.hostname or adresse.username
                      or adresse.password or adresse.query or adresse.fragment or not cle
                      or adresse.hostname in {"localhost", "127.0.0.1", "::1"}):
            raise ErreurAPI("Configurez PSI_API_URL en HTTPS et PSI_API_KEY dans les secrets du service.")
        if cle and adresse.scheme != "https" and adresse.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ErreurAPI("HTTPS est obligatoire pour transmettre la clé au serveur distant.")
        reponse = httpx.post(url + "/predict", params={"explain": "true"},
                             headers={"X-API-Key": cle} if cle else {},
                             json={"title": titre, "description": description},
                             timeout=float(os.getenv("PSI_API_TIMEOUT", "20")), trust_env=False)
    except (httpx.RequestError, ValueError):
        raise ErreurAPI("Service de prédiction indisponible. Démarrez "
                        "python -m uvicorn api.main:app --host 127.0.0.1 --port 8000.") from None
    if reponse.status_code == 422:
        raise ErreurAPI("Vérifiez la description obligatoire et la limite de 100 000 caractères par champ.")
    if reponse.status_code == 503:
        raise ErreurAPI("Service de prédiction indisponible. Vérifiez le manifeste et les modèles sur le serveur.")
    if reponse.status_code != 200:
        raise ErreurAPI("Le service a rencontré une erreur pendant l’analyse.")
    try:
        return Prediction.model_validate_json(reponse.content).model_dump(by_alias=True)
    except ValidationError:
        raise ErreurAPI("Réponse du service illisible ou incomplète.") from None
