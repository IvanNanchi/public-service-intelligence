import numpy as np
import pytest

from psi.aspects import aspect_metrics


def test_omission_reste_une_erreur_de_polarite():
    lignes, _, matrices = aspect_metrics([0, 1, 3, 1], [0, 0, 3, 1])
    detection, polarite = lignes[1:]
    assert detection["omissions"] == 1
    assert detection["rappel"] == pytest.approx(2/3)
    assert polarite["accuracy"] == pytest.approx(2/3)
    assert polarite["f1_macro"] == pytest.approx((2/3 + 1)/2)
    assert matrices["polarite"].tolist() == [[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]]


def test_toutes_nulles_et_classes_absentes():
    lignes, classes, _ = aspect_metrics([0, 3], [0, 0])
    assert lignes[1]["fn"] == 1 and np.isnan(lignes[1]["precision"])
    assert lignes[2]["f1_macro"] == 0
    assert any(c["absente"] for c in classes)
    assert np.isnan(aspect_metrics([0], [1])[0][2]["accuracy"])


def test_aucune_observation():
    lignes, _, matrices = aspect_metrics([], [])
    assert all(np.isnan(ligne["f1_macro"]) for ligne in lignes)
    assert matrices["etats"].shape == (4, 4)
    for vrai, pred in [([1], []), ([4], [0])]:
        with pytest.raises(ValueError):
            aspect_metrics(vrai, pred)
