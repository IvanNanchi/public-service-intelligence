"""Prédiction locale avec les deux pipelines sélectionnés en E09."""
import json
from functools import lru_cache
from pathlib import Path

from psi import config, manifest
from psi.model_io import ModelUnavailable
from psi.text import build_text, nettoyer_partie


class InputError(ValueError):
    """Le récit est absent après nettoyage."""


def preparer_texte(title, description):
    if not nettoyer_partie(description):
        raise InputError("Veuillez saisir une description.")
    texte = build_text(title, description)
    if len(texte) <= 20_000:
        return texte, []
    # Réserver cinq caractères au séparateur pour rester dans la limite.
    return texte[:10_000] + " ... " + texte[-9_995:], ["Texte tronqué à 20 000 caractères."]


@lru_cache(maxsize=1)
def _charger(chemin, contenu, modifications):
    # Le chemin et le contenu du manifeste forment la clé, jamais le texte saisi.
    choix = json.loads(contenu)
    manifest.verifier_entete(choix)
    config.run_paths(choix["mode"], choix["version"])  # Valide le nom de version.
    composants = manifest.charger_composants(choix)
    return choix, composants


def charger_selection(manifest_path=None):
    chemin = Path(manifest_path or config.MANIFEST).resolve()
    try:
        contenu = chemin.read_bytes()
        # Un fichier retiré ou remplacé doit aussi invalider un modèle déjà en mémoire.
        infos = json.loads(contenu)["composants"]
        modifications = []
        for info in infos.values():
            fichier = (config.ROOT / info["chemin"]).stat()
            modifications.append((fichier.st_size, fichier.st_mtime_ns, fichier.st_ctime_ns))
        return _charger(chemin, contenu, tuple(modifications))
    except Exception as erreur:
        raise ModelUnavailable(f"Chargement impossible depuis {chemin} : {erreur}") from erreur


def predict_experience(title, description, manifest_path=None, *, selection=None):
    """Prédire le ressenti et les cinq annotations dans leur ordre d'entraînement."""
    texte, warnings = preparer_texte(title, description)
    choix, composants = selection if selection is not None else charger_selection(manifest_path)
    global_ = composants["global"]
    aspects = composants["aspects"]
    try:
        sentiment = int(global_.predict([texte])[0])
        etats = aspects.predict([texte])[0]
        # Pour chaque sortie, retourner le score de la classe annoncée.
        # Le manifeste a vérifié que les classes sont ordonnées de 0 à n-1.
        scores = {"global": None, "aspects": None}
        if hasattr(global_, "predict_proba"):
            scores["global"] = float(global_.predict_proba([texte])[0, sentiment])
        if hasattr(aspects, "predict_proba"):
            probabilites = aspects.predict_proba([texte])
            scores["aspects"] = {nom: float(proba[0, etat]) for nom, proba, etat
                                 in zip(config.ASPECTS, probabilites, etats, strict=True)}
        predictions = {nom: config.ASPECT_STATES[etat] for nom, etat
                       in zip(config.ASPECTS, etats, strict=True)}
        familles = {"global": type(global_["modele"]).__name__,
                    "aspects": type(aspects["modele"].estimators_[0]).__name__}
        return {"global_sentiment": config.SENTIMENTS[sentiment], "aspects": predictions,
                "model_version": choix["version"], "models": familles, "scores": scores,
                "warnings": warnings + ["La calibration des probabilités n’a pas été évaluée."]}
    except Exception as erreur:
        raise ModelUnavailable("La prédiction a échoué. Vérifiez la compatibilité des pipelines.") from erreur
