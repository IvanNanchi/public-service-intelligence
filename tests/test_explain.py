import pytest

from psi import config
from psi.explain import expliquer
from psi.model_io import load_component


def test_score_et_termes(selection):
    pipeline = load_component(config.ROOT / selection["composants"]["global"]["chemin"])
    # Un terme du vocabulaire fictif garantit une contribution active.
    mot = pipeline["tfidf"].get_feature_names_out()[0]
    for texte in [mot, "xxyyzzkk"]:
        resultat = expliquer(None, texte)
        classe = config.SENTIMENTS.index(resultat["classe"])
        score = pipeline.decision_function([texte])[0, classe]
        termes = resultat["termes"]
        assert bool(termes) == (texte == mot)
        assert resultat["biais"] + sum(t["contribution"] for t in termes) == pytest.approx(score)


def test_modele_incompatible(monkeypatch):
    from psi import explain
    monkeypatch.setattr(explain, "charger_selection", lambda _: ({}, {"global": {"modele": object()}}))
    assert not expliquer(None, "Accueil")["disponible"]
