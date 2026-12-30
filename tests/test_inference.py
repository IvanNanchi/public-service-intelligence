import json

import joblib
import pytest
from sklearn.svm import LinearSVC

from psi import config, manifest
from psi.inference import InputError, predict_experience, preparer_texte
from psi.model_io import ModelUnavailable, ecrire_json, load_component
from psi.text import build_text


def test_predictions_directes(selection):
    config.SPLITS.unlink()
    config.CLEAN.unlink()
    modeles = {role: load_component(config.ROOT / info["chemin"])
               for role, info in selection["composants"].items()}
    for recit in ["Merci pour cet accueil très agréable.", "Je n’ai reçu aucune réponse.",
                  "La conseillère a été très aimable, mais après trois semaines je n’ai toujours pas de réponse.",
                  "xxyyzzkk"]:
        texte = build_text(None, recit)
        resultat = predict_experience(None, recit)
        assert resultat == predict_experience(None, recit)
        assert json.loads(json.dumps(resultat, allow_nan=False)) == resultat
        assert list(resultat["aspects"]) == config.ASPECTS
        assert resultat["global_sentiment"] == config.SENTIMENTS[modeles["global"].predict([texte])[0]]
        etats = modeles["aspects"].predict([texte])[0]
        assert list(resultat["aspects"].values()) == [config.ASPECT_STATES[i] for i in etats]
        assert resultat["model_version"] == selection["version"]
        assert set(resultat["models"].values()) == {"LogisticRegression"}
        assert 0 <= resultat["scores"]["global"] <= 1
        assert list(resultat["scores"]["aspects"]) == config.ASPECTS


@pytest.mark.parametrize("description", [None, "", "  \n ", "<p>&nbsp;</p>"])
def test_description_manquante(description):
    with pytest.raises(InputError):
        predict_experience("Titre seul", description)


def test_limite(selection):
    recit = "é" * 20_000
    assert preparer_texte(None, recit) == (recit, [])
    texte, alertes = preparer_texte("Début", recit + "fin")
    assert len(texte) == 20_000 and texte.startswith("Début") and texte.endswith("fin")
    assert alertes[0] in predict_experience("Début", recit + "fin")["warnings"]


def test_rechargement_et_erreurs(selection, tmp_path):
    chemin = tmp_path / "choix.json"
    with pytest.raises(ModelUnavailable):
        predict_experience(None, "Accueil", chemin)
    ecrire_json(chemin, selection)
    assert predict_experience(None, "Accueil", chemin)["model_version"] == "synthetique"
    selection["version"] = "deux"
    ecrire_json(chemin, selection)
    assert predict_experience(None, "Accueil", chemin)["model_version"] == "deux"
    selection["composants"]["global"]["sha256"] = "incorrect"
    ecrire_json(chemin, selection)
    with pytest.raises(ModelUnavailable, match="Empreinte"):
        predict_experience(None, "Accueil", chemin)
    (config.ROOT / selection["composants"]["global"]["chemin"]).unlink()
    with pytest.raises(ModelUnavailable):
        predict_experience(None, "Accueil", chemin)


def test_svm_sans_probabilite(selection):
    info = selection["composants"]["global"]
    chemin = config.ROOT / info["chemin"]
    pipeline = load_component(chemin)
    pipeline.set_params(modele=LinearSVC())
    pipeline.fit(["mauvais accueil", "dossier traité", "excellent service"], [0, 1, 2])
    chemin = chemin.with_name("svm.joblib")
    joblib.dump(pipeline, chemin)
    info.update(modele="svm", chemin=chemin.relative_to(config.ROOT).as_posix(), sha256=manifest.sha(chemin))
    ecrire_json(config.MANIFEST, selection)
    resultat = predict_experience(None, "Bon accueil")
    assert resultat["models"]["global"] == "LinearSVC"
    assert resultat["scores"]["global"] is None
