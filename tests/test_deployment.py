"""Contrôles cloud hors ligne, avec des données et des secrets fictifs."""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from app import api_client
from psi import config, kpi
from scripts.prepare_deploy import assembler


def test_preparation_fictive(selection, tmp_path):
    from psi.cleaning import clean_experiences
    avis, _, _ = clean_experiences(pd.read_parquet(config.CLEAN))
    avis.to_parquet(config.CLEAN)
    destination = tmp_path / "sortie"
    assembler(destination)
    front = destination / "frontend"
    projection = pd.read_parquet(front / "data/processed/experiences.parquet")
    assert not {"title", "description", "business_tags"} & set(projection)
    assert list(projection.experience_id) == list(range(len(projection)))
    assert kpi.summary(projection) == kpi.summary(pd.read_parquet(config.CLEAN))
    assert not list(front.rglob("*.joblib"))
    assert not list((destination / "backend").rglob("*.parquet"))
    assert "scikit-learn" not in (front / "requirements.txt").read_text()
    assert json.loads((destination / "backend/artifacts/manifest.json").read_text(encoding="utf-8")) == selection


def test_acces_cloud(selection, monkeypatch):
    client = TestClient(app)
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("PSI_API_KEY", raising=False)
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 503
    corps = {"description": "Accueil fictif"}
    assert client.post("/predict", json=corps).status_code == 503
    monkeypatch.setenv("PSI_API_KEY", "cle-fictive")
    assert client.post("/predict", json=corps).status_code == 401
    assert client.post("/predict", headers={"X-API-Key": "cle-fictive"}, json=corps).status_code == 200


def test_configuration_distante(monkeypatch):
    monkeypatch.setenv("PSI_CLOUD", "1")
    monkeypatch.delenv("PSI_API_URL", raising=False)
    with pytest.raises(api_client.ErreurAPI, match="HTTPS"):
        api_client.predire("", "Exemple")
    monkeypatch.setenv("PSI_API_URL", "https://exemple.invalid")
    monkeypatch.setenv("PSI_API_KEY", "cle-fictive")
    def simuler(url, **options):
        assert url == "https://exemple.invalid/predict"
        assert options["headers"] == {"X-API-Key": "cle-fictive"}
        return api_client.httpx.Response(503)
    monkeypatch.setattr(api_client.httpx, "post", simuler)
    with pytest.raises(api_client.ErreurAPI, match="indisponible"):
        api_client.predire("", "Exemple")


def test_poids_fictif_corrompu(selection):
    client = TestClient(app)
    assert client.get("/ready").is_success
    fichier = config.ROOT / selection["composants"]["global"]["chemin"]
    # Seul le fichier temporaire de la fixture est modifié.
    with fichier.open("ab") as sortie:
        sortie.write(b"alteration de recette")
    assert client.get("/ready").status_code == 503
    assert client.get("/health").is_success
