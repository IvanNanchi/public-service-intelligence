"""Contrat JSON partagé par FastAPI et son client Streamlit."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from psi import config
from psi.text import nettoyer_partie

Probabilite = Annotated[float, Field(ge=0, le=1)]
Sentiment = Literal["Négatif", "Neutre", "Positif"]
Etat = Literal["non_identifie", "negatif", "neutre", "positif"]


class Saisie(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str | None = Field(default=None, max_length=100_000)
    description: str = Field(max_length=100_000)

    @field_validator("description")
    @classmethod
    def description_requise(cls, valeur):
        if not nettoyer_partie(valeur):
            raise ValueError("Description obligatoire")
        return valeur


def cinq_aspects(valeurs):
    if valeurs is not None and set(valeurs) != set(config.ASPECTS):
        raise ValueError("Cinq aspects attendus")
    return valeurs


class Modeles(BaseModel):
    global_: str = Field(alias="global")
    aspects: str


class Scores(BaseModel):
    global_: Probabilite | None = Field(alias="global")
    aspects: dict[str, Probabilite] | None

    _verifier = field_validator("aspects")(cinq_aspects)


class Terme(BaseModel):
    terme: str
    contribution: float


class Explication(BaseModel):
    classe: Sentiment
    modele: str
    model_version: str
    biais: float
    score_lineaire: float
    somme_avec_biais: float
    termes: list[Terme]


class Prediction(BaseModel):
    global_sentiment: Sentiment
    aspects: dict[str, Etat]
    model_version: str
    models: Modeles
    scores: Scores
    warnings: list[str]
    explanation: Explication | None = None

    _verifier = field_validator("aspects")(cinq_aspects)
