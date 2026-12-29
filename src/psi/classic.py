"""E05. Références majoritaire et linéaires, sélection sur la validation."""
import argparse
import time
import warnings

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from psi import config
from psi.dataset import charger_mode
from psi.model_io import load_component, mesures, nouvelle_experience, terminer
from psi.text import MOTS_PUBLICS


def vectoriseur(mode):
    # Aucun mot vide retiré : « pas », « jamais » et « n' » peuvent changer le sens.
    return TfidfVectorizer(ngram_range=(1, 2), min_df=1 if mode == "smoke" else 3,
                           max_features=50000, token_pattern=r"(?u)\b\w+\b")


def coefficients_publics(pipeline):
    noms = pipeline["tfidf"].get_feature_names_out()
    autorises = [i for i, terme in enumerate(noms) if all(mot in MOTS_PUBLICS for mot in terme.split())]
    tableau = {}
    for classe, ligne in zip(pipeline["modele"].classes_, pipeline["modele"].coef_):
        indices = sorted(autorises, key=lambda i: ligne[i], reverse=True)
        tableau[config.SENTIMENTS[classe]] = [(noms[i], round(float(ligne[i]), 4)) for i in indices[:8]]
    return tableau


def sauvegarder(modele, chemin, textes):
    avant = modele.predict(textes)
    joblib.dump(modele, chemin, compress=3)
    apres = load_component(chemin).predict(textes)
    if not np.array_equal(avant, apres):
        raise ValueError("Prédictions différentes après rechargement.")
    return avant


def ajuster(modele, x, y, alertes):
    # Si un solveur atteint sa limite, refaire l'ajustement avec davantage d'itérations.
    for tentative in range(2):
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always", ConvergenceWarning)
            modele.fit(x, y)
        convergence = [m for m in messages if issubclass(m.category, ConvergenceWarning)]
        if not convergence:
            break
        alertes.append({"modele": type(modele).__name__, "limite": modele.max_iter, "C": modele.C})
        if tentative == 0:
            modele.set_params(max_iter=2 * modele.max_iter)
    return modele


def entrainer(mode):
    train, val = charger_mode(mode)
    valeurs_c = [1] if mode == "smoke" else [.3, 1, 3]
    tfidf = vectoriseur(mode)
    params = {"C": valeurs_c, "ngrammes": [1, 2], "min_df": tfidf.min_df,
              "max_features": tfidf.max_features, "class_weight": "balanced", "iterations_initiales": 500}
    art, rep, bilan = nouvelle_experience(mode, "classic", train, val, params)
    debut = time.perf_counter()
    bilan["modeles"] = {}
    bilan["convergence"] = []
    baseline = DummyClassifier(strategy="most_frequent").fit(train.texte, train.sentiment)
    pred = sauvegarder(baseline, art / "majoritaire.joblib", val.texte)
    bilan["modeles"]["majoritaire"] = mesures(val.sentiment, pred)

    # Une seule vectorisation apprise sur le train, partagée par toutes les régressions.
    x = tfidf.fit_transform(train.texte)
    x_val = tfidf.transform(val.texte)
    bilan["vocabulaire"] = len(tfidf.vocabulary_)
    familles = {"logistique": LogisticRegression(max_iter=500, class_weight="balanced", random_state=config.SEED),
                "svm": LinearSVC(max_iter=500, class_weight="balanced", random_state=config.SEED)}
    meilleur_c = {}
    for nom, base in familles.items():
        scores = {}
        meilleur = -1
        for c in valeurs_c:
            modele = ajuster(clone(base).set_params(C=c), x, train.sentiment, bilan["convergence"])
            score = mesures(val.sentiment, modele.predict(x_val))["f1_macro"]
            scores[str(c)] = score
            if score > meilleur:
                meilleur = score
                meilleur_c[nom] = c
                retenu = Pipeline([("tfidf", tfidf), ("modele", modele)])
        pred = sauvegarder(retenu, art / f"{nom}.joblib", val.texte)
        bilan["modeles"][nom] = mesures(val.sentiment, pred)
        bilan["modeles"][nom].update(C=meilleur_c[nom], essais=scores, coefficients=coefficients_publics(retenu))

    # Les cinq sorties ont le même ordre que les cinq colonnes de cibles.
    effectifs = {}
    for aspect in config.ASPECTS:
        effectifs[aspect] = train[aspect].value_counts().reindex(range(len(config.ASPECT_STATES)), fill_value=0).to_dict()
    bilan["effectifs_aspects_train"] = effectifs
    if all(train[a].nunique() >= 2 for a in config.ASPECTS):
        sorties = MultiOutputClassifier(clone(familles["logistique"]).set_params(C=meilleur_c["logistique"]))
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always", ConvergenceWarning)
            sorties.fit(x, train[config.ASPECTS])
        if any(issubclass(m.category, ConvergenceWarning) for m in messages):
            bilan["convergence"].append({"modele": "aspects", "limite": 500})
            sorties.set_params(estimator__max_iter=1500)
            sorties.fit(x, train[config.ASPECTS])
        pipeline = Pipeline([("tfidf", tfidf), ("modele", sorties)])
        pred = sauvegarder(pipeline, art / "aspects.joblib", val.texte)
        assert pred.shape == (len(val), len(config.ASPECTS))
        bilan["forme_aspects"] = list(pred.shape)
    else:
        bilan["aspects_indisponibles"] = "Au moins une sortie a moins de deux classes dans le train."
    bilan["rechargement_verifie"] = True
    terminer(art, rep, bilan, debut)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "quick"], default="smoke")
    with threadpool_limits(limits=2):
        entrainer(parser.parse_args().mode)
