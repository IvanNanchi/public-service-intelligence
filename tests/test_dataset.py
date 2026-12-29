import pandas as pd
import pytest

from psi import config, dataset, fixture


def test_groupes_codes_et_conflit(tmp_path):
    source = pd.DataFrame(fixture.fixture_rows(60)[:60])
    source.loc[1, ["title", "description"]] = source.loc[0, ["title", "description"]].str.upper().to_list()
    avis = dataset.preparer(source)
    assert avis.loc[0, "group_id"] == avis.loc[1, "group_id"]
    assert avis.loc[0, "sentiment"] == config.SENTIMENTS.index("Négatif")
    assert avis.loc[1, "accessibility"] == 0
    partitions = dataset.repartir(avis)
    assert len(partitions) == len(source)
    assert partitions.experience_id.is_unique
    assert partitions.groupby("group_id").split.nunique().max() == 1
    assert partitions.equals(dataset.repartir(avis.sample(frac=1, random_state=5)))
    chemin = tmp_path / "splits.parquet"
    dataset.figer(partitions, chemin)
    dataset.figer(partitions, chemin)
    with pytest.raises(ValueError, match="Conflit"):
        dataset.figer(partitions.iloc[1:], chemin)
    assert len(pd.read_parquet(chemin)) == len(source)


def test_refus_modalites_et_id():
    for colonne, valeur in [("sentiment", None), ("relationship", "inconnu"), ("experience_id", "")]:
        source = pd.DataFrame([fixture.row(0)])
        source.loc[0, colonne] = valeur
        with pytest.raises(ValueError):
            dataset.preparer(source)


def test_chargement_meme_ordre_sans_test(tmp_path, monkeypatch):
    source = pd.DataFrame(fixture.fixture_rows(120)[:120])
    monkeypatch.setattr(config, "CLEAN", tmp_path / "clean.parquet")
    monkeypatch.setattr(config, "SPLITS", tmp_path / "splits.parquet")
    splits = dataset.repartir(dataset.preparer(source))
    splits.to_parquet(config.SPLITS)
    source.to_parquet(config.CLEAN)
    train, val = dataset.charger_mode("smoke")
    source.sample(frac=1, random_state=4).to_parquet(config.CLEAN)
    train2, val2 = dataset.charger_mode("smoke")
    assert train.equals(train2) and val.equals(val2)
    reserve = set(splits.loc[splits.split == "test", "experience_id"])
    assert reserve.isdisjoint(train.experience_id) and reserve.isdisjoint(val.experience_id)
