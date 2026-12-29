import pytest

from psi import config, manifest


def test_mode_et_ordre_refuses():
    with pytest.raises(ValueError):
        manifest.verifier({"schema": 1, "mode": "smoke"})
    with pytest.raises(ValueError):
        manifest.verifier({"schema": 1, "mode": "quick", "graine": config.SEED, "classes": []})


def test_publication_exclusive(tmp_path):
    path = tmp_path / "trace.json"
    manifest.creer_json(path, {"version": 1})
    with pytest.raises(FileExistsError):
        manifest.creer_json(path, {"version": 2})
    assert manifest.lire(path) == {"version": 1}
