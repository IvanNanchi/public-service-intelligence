import pandas as pd

from psi.text import build_text, groupe_texte


def test_valeurs_absentes_et_separation():
    for vide in [None, float("nan"), pd.NA, "  "]:
        assert build_text(vide, vide) == ""
        assert build_text(vide, "Bonjour") == "Bonjour"
    assert build_text("Titre", "Description") == "Titre\n\nDescription"


def test_html_accents_et_negation():
    source = "  &lt;p&gt;Je n'ai pas   attendu&lt;/p&gt; <2 jours ! <inconnu>"
    assert build_text("E\u0301cran", source) == "Écran\n\nJe n'ai pas attendu <2 jours ! <inconnu>"
    assert groupe_texte("Écran\n\nTrès bien") == groupe_texte("éCRAN très  bien")
