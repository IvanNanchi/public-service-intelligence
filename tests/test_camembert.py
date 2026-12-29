import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import CamembertConfig, CamembertForSequenceClassification, PreTrainedTokenizerFast

from psi import camembert, config


def test_petit_modele_entierement_local(tmp_path):
    lexique = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "Écran": 4, "utile": 5}
    moteur = Tokenizer(WordLevel(lexique, unk_token="<unk>"))
    moteur.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=moteur, pad_token="<pad>", unk_token="<unk>")
    conf = CamembertConfig(vocab_size=len(lexique), hidden_size=12, num_hidden_layers=1,
                           num_attention_heads=2, intermediate_size=16, num_labels=len(config.SENTIMENTS))
    modele = CamembertForSequenceClassification(conf).eval()
    total = sum(p.numel() for p in modele.parameters())
    assert 0 < camembert.choisir_parametres(modele, "head") < total
    assert not any(p.requires_grad for p in modele.base_model.parameters())
    textes = ["Écran utile", "utile"]
    tokens = camembert.encoder_lot(tokenizer, textes, "cpu")
    assert tokens["attention_mask"].tolist() == [[1, 1], [1, 0]]
    sortie = modele(**tokens, labels=torch.tensor([0, 1]))
    assert sortie.logits.shape == (2, len(config.SENTIMENTS)) and torch.isfinite(sortie.loss)
    cache = camembert.representations(modele, tokenizer, textes, "cpu", 2)
    assert torch.allclose(modele.classifier(cache), sortie.logits, atol=1e-6)
    assert camembert.choisir_parametres(modele, "finetune") == total
    modele.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    tok_relu, relu = camembert.charger_local(tmp_path)
    assert torch.equal(sortie.logits, relu(**camembert.encoder_lot(tok_relu, textes, "cpu")).logits)
