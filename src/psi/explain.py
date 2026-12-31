"""Influence des termes sur le score linéaire du ressenti global."""
import numpy as np

from psi import config
from psi.inference import charger_selection, preparer_texte


def expliquer(title, description, manifest_path=None, limite=10, *, selection=None):
    """Expliquer la classe prédite. Les termes sont triés par influence absolue."""
    texte, _ = preparer_texte(title, description)
    _, composants = selection if selection is not None else charger_selection(manifest_path)
    pipeline = composants["global"]
    modele = pipeline["modele"]
    if not hasattr(modele, "coef_") or not hasattr(modele, "decision_function"):
        return {"disponible": False, "raison": "Le modèle global ne fournit pas de score linéaire."}

    vecteur = pipeline["tfidf"].transform([texte]).tocsr()
    mots = pipeline["tfidf"].get_feature_names_out()
    classe = modele.predict(vecteur)[0]
    ligne = list(modele.classes_).index(classe)
    # Seuls les termes présents ont une valeur TF-IDF non nulle.
    poids = modele.coef_[ligne, vecteur.indices]
    contributions = vecteur.data * poids
    biais = float(modele.intercept_[ligne])
    score = float(modele.decision_function(vecteur)[0, ligne])
    somme = biais + float(contributions.sum())
    if not np.isclose(somme, score, rtol=1e-8, atol=1e-10):
        raise ValueError("Les contributions ne reproduisent pas le score linéaire.")
    ordre = np.argsort(-np.abs(contributions))[:max(0, limite)]
    return {"disponible": True, "classe": config.SENTIMENTS[classe], "biais": biais,
            "score_lineaire": score, "somme_avec_biais": somme,
            "termes": [{"terme": str(mots[vecteur.indices[i]]),
                        "contribution": float(contributions[i])} for i in ordre]}
