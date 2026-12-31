"""Recette des trois pages avec des fichiers temporaires et des récits fictifs."""
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from psi import config, fixture
from psi.cleaning import clean_experiences
from psi import evaluate

APP = Path(__file__).resolve().parents[1] / "app/main.py"


@pytest.fixture
def application(tmp_path, monkeypatch):
    # Les chemins temporaires reproduisent le fonctionnement de PSI_ROOT.
    monkeypatch.setenv("PSI_ROOT", str(tmp_path))
    monkeypatch.setattr(config, "ROOT", tmp_path)
    def evaluation_interdite(*args, **kwargs):
        pytest.fail("L’application a demandé une évaluation ou un entraînement.")
    monkeypatch.setattr(evaluate, "finaliser", evaluation_interdite)
    monkeypatch.setattr("sklearn.pipeline.Pipeline.fit", evaluation_interdite)
    for cle, nom in [("MANIFEST", "manifest.json"), ("REPORTS", "reports"),
                     ("ARTIFACTS", "artifacts"), ("CLEAN", "clean.parquet")]:
        monkeypatch.setattr(config, cle, tmp_path / nom)
    lignes = [fixture.row(0, channel="A, B", region=None),
              fixture.row(1, channel="B, C", first_response_date=None)]
    avis, _, _ = clean_experiences(pd.DataFrame(lignes))
    avis.to_parquet(config.CLEAN)
    return AppTest.from_file(str(APP), default_timeout=45).run()


def test_navigation_et_filtres(application):
    app = application
    assert not app.exception and app.metric[0].value == "2"
    assert "Non renseigné" in app.multiselect(key="regions").options
    app.multiselect(key="canaux").select("A").run()
    assert app.metric[0].value == "1"
    app.date_input(key="periode").set_value((date(2024, 1, 1), date(2024, 2, 1))).run()
    assert [m.value for m in app.metric] == ["0", "Non disponible", "Non disponible", "Non disponible"]
    app.button[0].click().run()
    assert app.metric[0].value == "2" and not app.multiselect(key="canaux").value
    app.multiselect(key="canaux").select("C").run()
    assert app.metric[3].value == "Non disponible"
    app.date_input(key="periode").set_value((date(2025, 1, 1),)).run()
    assert any("deux bornes" in message.value for message in app.info)
    for fichier, titre in [("analyse", "Analyse NLP"), ("comparaison", "Comparaison des modèles")]:
        app.switch_page(f"views/{fichier}.py").run()
        assert not app.exception and app.title[0].value == titre


def test_formulaire(application, monkeypatch):
    app = application.switch_page("views/analyse.py").run()
    import api_client

    def refuser(titre, description):
        raise api_client.ErreurAPI("Service de prédiction indisponible" if description else "Vérifiez la description")

    monkeypatch.setattr(api_client, "predire", refuser)
    app.button[-1].click().run()
    assert "description" in app.warning[0].value
    app.text_area[0].set_value("Exemple fictif")
    app.button[-1].click().run()
    assert "Service de prédiction indisponible" in app.warning[0].value
    appels = []

    def predire(titre, description):
        appels.append((titre, description))
        return {"global_sentiment": "Neutre", "aspects": dict.fromkeys(config.ASPECTS, "non_identifie"),
                "models": {"global": "LinearSVC", "aspects": "LogisticRegression"}, "model_version": "fictif",
                "scores": {"global": None, "aspects": None}, "warnings": ["Texte tronqué"], "explanation": None}

    monkeypatch.setattr(api_client, "predire", predire)
    app.text_area[0].set_value("x" * 20001)
    app.button[-1].click().run()
    assert not app.exception and len(appels) == 1 and appels[0][0] == ""
    assert app.metric[0].value == "Neutre"
    assert app.dataframe[0].value["Aspect"].tolist() == config.ASPECT_NAMES
    assert not any("Probabilité" in c.value for c in app.caption)
    assert any("tronqué" in c.value for c in app.info)


def test_rapport_partiel(application):
    dossier = config.REPORTS / "quick/fictif/validation"
    dossier.mkdir(parents=True)
    (dossier / "metrics.csv").write_text("modele,accuracy,f1_macro\nmodele_fictif,0.75,0.63\n")
    app = application.switch_page("views/comparaison.py").run()
    assert not app.exception
    assert app.dataframe[0].value.iloc[0]["f1_macro"] == 0.63
    assert any("modele_fictif_confusion.csv" in message.value for message in app.info)
    assert any("aspect_metrics.csv" in message.value for message in app.info)
    (dossier / "metrics.csv").write_text("modele,accuracy,f1_macro\nmodele_fictif,0.75,0.67\n")
    app.run()
    assert app.dataframe[0].value.iloc[0]["f1_macro"] == 0.67
