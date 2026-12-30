"""Cycle E09 intégral sur un corpus fictif et des chemins temporaires."""
import pandas as pd
import pytest

from psi import config, evaluate, manifest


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
