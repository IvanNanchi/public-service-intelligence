"""Cycle E09 intégral sur un corpus fictif et des chemins temporaires."""
import joblib
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import make_pipeline, Pipeline

from psi import config, dataset, evaluate, fixture, manifest


@pytest.fixture
def selection(tmp_path, monkeypatch):
    for nom, chemin in {"ROOT": ".", "REPORTS": "reports", "ARTIFACTS": "artifacts",
                        "MANIFEST": "artifacts/manifest.json", "CLEAN": "clean.parquet",
                        "SPLITS": "splits.parquet"}.items():
        monkeypatch.setattr(config, nom, tmp_path / chemin)
    source = pd.DataFrame(fixture.fixture_rows(150)[:150])
    source.to_parquet(config.CLEAN)
    decoupe = dataset.repartir(dataset.preparer(source))
    decoupe.to_parquet(config.SPLITS)
    train, val = dataset.charger_mode("quick")
    art, rep = config.run_paths("quick", "source")
    art = art / "classic"
    rep = rep / "classic"
    art.mkdir(parents=True)
    rep.mkdir(parents=True)
    rapport = {"versions": {}}
    for nom, table in [("train", train), ("validation", val)]:
        rapport[nom] = len(table)
        rapport["empreinte_" + nom] = manifest.signature(table.experience_id)
    manifest.creer_json(rep / "resultats.json", rapport)
    for nom, estimateur, y in [("logistique", LogisticRegression(), train.sentiment),
                              ("aspects", MultiOutputClassifier(LogisticRegression()), train[config.ASPECTS])]:
        modele = Pipeline([("tfidf", TfidfVectorizer()), ("modele", estimateur)]).fit(train.texte, y)
        joblib.dump(modele, art / (nom + ".joblib"))
    m = manifest.construire("synthetique", "source", "logistique")
    manifest.figer(m)
    return m


def test_cycle_et_refus_deuxieme_acces(selection):
    evaluate.finaliser()
    _, rep = config.run_paths("quick", selection["version"])
    assert len(pd.read_csv(rep / "test/metrics.csv")) == 1
    assert len(pd.read_csv(rep / "test/aspect_metrics.csv")) == 15
    with pytest.raises(FileExistsError):
        evaluate.finaliser()


@pytest.mark.parametrize("anomalie", ["manquant", "vide", "mode", "interruption"])
def test_echec_avant_test(selection, anomalie, monkeypatch):
    def interdit(*args):
        pytest.fail("Lecture du test interdite")
    monkeypatch.setattr(evaluate, "lire_test", interdit)
    if anomalie == "manquant":
        (config.ROOT / selection["composants"]["global"]["chemin"]).unlink()
    elif anomalie == "interruption":
        manifest.creer_json(config.REPORTS / "e09_acces_test.json", {"version": "autre"})
    else:
        if anomalie == "vide":
            selection["composants"] = {}
        else:
            selection["mode"] = "smoke"
        from psi.model_io import ecrire_json
        ecrire_json(config.MANIFEST, selection)
    with pytest.raises((ValueError, FileNotFoundError, FileExistsError)):
        evaluate.finaliser()
    assert not (config.REPORTS / "e09_succes_test.json").exists()
