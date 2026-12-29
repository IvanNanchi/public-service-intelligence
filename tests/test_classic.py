import pandas as pd
import numpy as np

from psi import classic, config, dataset, fixture
from psi.model_io import load_component


def test_vocabulaire_train_et_aspects(tmp_path, monkeypatch):
    source = pd.DataFrame(fixture.fixture_rows(72)[:72])
    avis = dataset.preparer(source)
    train, val = avis.iloc[:60].copy(), avis.iloc[60:].copy()
    val["texte"] += " motuniquementvalidation"
    monkeypatch.setattr(classic, "charger_mode", lambda mode: (train, val))
    monkeypatch.setattr(config, "ARTIFACTS", tmp_path / "artefacts")
    monkeypatch.setattr(config, "REPORTS", tmp_path / "rapports")
    classic.entrainer("smoke")
    dossier = next(config.ARTIFACTS.glob("smoke/*/classic"))
    modele = load_component(dossier / "logistique.joblib")
    assert "motuniquementvalidation" not in modele["tfidf"].vocabulary_
    assert modele["tfidf"].transform(val.texte).format == "csr"
    for nom in ["majoritaire", "logistique", "svm"]:
        assert load_component(dossier / (nom + ".joblib")).predict(val.texte).shape == (len(val),)
    aspects = load_component(dossier / "aspects.joblib").predict(val.texte)
    assert aspects.shape == (len(val), len(config.ASPECTS))
    assert np.isin(aspects, range(len(config.ASPECT_STATES))).all()
