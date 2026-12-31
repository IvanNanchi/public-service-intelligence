import httpx
import pytest

from app import api_client


@pytest.mark.parametrize("statut,contenu", [(422, "{}"), (503, "{}"), (500, "{}"),
                                            (200, "illisible"), (200, '{"aspects": {}}')])
def test_reponses_invalides(monkeypatch, statut, contenu):
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(statut, text=contenu))
    with pytest.raises(api_client.ErreurAPI):
        api_client.predire(None, "Accueil")


def test_timeout(monkeypatch):
    def delai(*a, **k):
        raise httpx.ReadTimeout("Délai dépassé")

    monkeypatch.setattr(httpx, "post", delai)
    with pytest.raises(api_client.ErreurAPI, match="Service de prédiction indisponible"):
        api_client.predire(None, "Accueil")
