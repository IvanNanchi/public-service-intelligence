import joblib
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline

from psi import config, dataset, fixture, manifest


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
