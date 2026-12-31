"""Contrat HTTP et cohérence des modèles, sans accès au corpus réel."""
import pytest
from fastapi.testclient import TestClient

from api import main
from psi import config
from psi.explain import expliquer
from psi.inference import predict_experience

client = TestClient(main.app)


def test_disponibilite(selection):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json()["model_version"] == selection["version"]
    (config.ROOT / selection["composants"]["global"]["chemin"]).unlink()
    assert client.get("/ready").status_code == 503
    config.MANIFEST.unlink()
    assert client.post("/predict", json={"description": "Exemple"}).status_code == 503
    assert client.get("/health").is_success


@pytest.mark.parametrize("saisie", [{}, {"description": None}, {"description": "  <p></p>"},
                                    {"title": 123, "description": "CONFIDENTIEL"}, {"description": ["CONFIDENTIEL"]},
                                    {"description": "CONFIDENTIEL" * 10001}])
def test_erreur_sans_echo(saisie):
    reponse = client.post("/predict", json=saisie)
    assert reponse.status_code == 422
    assert "CONFIDENTIEL" not in reponse.text and "input" not in reponse.text


def test_predictions_et_explications(selection):
    for titre, recit in [(None, "Très aimable"), ("Réponse", "Je n’ai toujours rien reçu."),
                         ("Accueil", "é" * 100000)]:
        corps = {"description": recit}
        if titre:
            corps["title"] = titre
        attendu = predict_experience(titre, recit)
        assert client.post("/predict", json=corps).json() == attendu
        detail = client.post("/predict?explain=true", json=corps).json()
        explication = detail.pop("explanation")
        assert detail == attendu
        assert explication.pop("model_version") == attendu["model_version"]
        assert explication.pop("modele") == attendu["models"]["global"]
        assert dict(explication, disponible=True) == expliquer(titre, recit)


def test_sorties_facultatives_et_erreur_interne(selection, monkeypatch):
    resultat = predict_experience(None, "Accueil")
    resultat["scores"] = {"global": None, "aspects": None}
    monkeypatch.setattr(main, "predict_experience", lambda *a, **k: resultat)
    monkeypatch.setattr(main, "expliquer", lambda *a, **k: {"disponible": False, "raison": "Non linéaire"})
    r = client.post("/predict?explain=true", json={"description": "Accueil"}).json()
    assert r["explanation"] is None and r["warnings"][-1] == "Non linéaire"
    assert r["scores"] == resultat["scores"]

    def echec(*args, **kwargs):
        raise RuntimeError("DONNEE_PRIVEE")

    monkeypatch.setattr(main, "predict_experience", echec)
    r = client.post("/predict", json={"description": "DONNEE_PRIVEE", "title": None})
    assert r.status_code == 500 and "DONNEE_PRIVEE" not in r.text
