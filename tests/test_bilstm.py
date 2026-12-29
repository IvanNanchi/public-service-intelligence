import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from psi import bilstm, config


def test_vocabulaire_troncature_et_padding(tmp_path):
    texte = "début jamais pas fini"
    vocab, longueur = bilstm.vocabulaire_train([texte])
    assert longueur == 4 and "absent" not in vocab
    avis = pd.DataFrame({"texte": [texte, "absent"], "sentiment": [0, 1]})
    exemples = bilstm.TextDataset(avis, vocab, 2)
    x, longueurs, cibles = bilstm.collate_fn([exemples[0], exemples[1]])
    assert x.tolist() == [[vocab["début"], vocab["fini"]], [bilstm.UNK, bilstm.PAD]]
    assert longueurs.shape == cibles.shape == (2,)
    arch = dict(taille_vocab=len(vocab) + 2, embedding=4, cache=4, dropout=.3)
    modele = bilstm.BiLSTM(**arch).eval()
    logits = modele(x, longueurs)
    assert logits.shape == (2, len(config.SENTIMENTS))
    assert torch.allclose(logits[1], modele(x[1:, :1], longueurs[1:])[0], atol=1e-6)
    chemin = tmp_path / "bilstm.pt"
    torch.save(dict(architecture=arch, poids=modele.state_dict(), vocabulaire=vocab, longueur_max=2), chemin)
    relu, _, _ = bilstm.charger(chemin)
    assert torch.equal(logits, relu(x, longueurs))
