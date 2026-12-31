"""Service local d’inférence. Aucun accès aux corpus ni aux partitions."""
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.schemas import Prediction, Saisie
from psi.explain import expliquer
from psi.inference import InputError, charger_selection, predict_experience
from psi.model_io import ModelUnavailable

app = FastAPI(title="Public Service Intelligence", version="1.0",
              description="Prédire les annotations d’un récit de service public.")


@app.exception_handler(RequestValidationError)
async def saisie_invalide(request: Request, erreur: RequestValidationError):
    # La réponse standard de Pydantic peut contenir la valeur rejetée.
    return JSONResponse(status_code=422, content={"detail": "Vérifiez le titre et la description."})


@app.exception_handler(ModelUnavailable)
async def selection_absente(request: Request, erreur: ModelUnavailable):
    return JSONResponse(status_code=503, content={"detail": "Modèles de prédiction indisponibles."})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    choix, _ = charger_selection()
    return {"status": "ready", "model_version": choix["version"]}


@app.post("/predict", response_model=Prediction, response_model_exclude_unset=True)
def predict(saisie: Saisie, explain: bool = False):
    try:
        # Les deux calculs utilisent exactement les mêmes objets, même en cas de publication simultanée.
        selection = charger_selection()
        resultat = predict_experience(saisie.title, saisie.description, selection=selection)
        if explain:
            detail = expliquer(saisie.title, saisie.description, selection=selection)
            if detail.pop("disponible"):
                resultat["explanation"] = dict(detail, modele=resultat["models"]["global"],
                                               model_version=resultat["model_version"])
            else:
                resultat["explanation"] = None
                resultat["warnings"].append(detail["raison"])
        return Prediction.model_validate(resultat)
    except InputError:
        raise HTTPException(422, "Veuillez saisir une description.") from None
    except ModelUnavailable:
        raise
    except Exception:
        raise HTTPException(500, "Erreur interne de prédiction.") from None
