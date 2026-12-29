"""E08. Évaluation des cinq sorties sur la validation quick uniquement."""
import argparse
import json
from uuid import uuid4

import numpy as np
import pandas as pd

from psi import config
from psi.dataset import charger_mode
from psi.model_io import load_component
from psi.text import empreinte


def ratio(a, b):
    return a / b if b else np.nan


def aspect_metrics(truth, pred):
    """Les lignes sont les états observés, les colonnes les états prédits."""
    vrai, predit = np.asarray(truth), np.asarray(pred)
    if vrai.ndim != 1 or vrai.shape != predit.shape:
        raise ValueError("Deux vecteurs de même longueur sont nécessaires.")
    if not np.isin(vrai, range(4)).all() or not np.isin(predit, range(4)).all():
        raise ValueError("Un état d’aspect doit être compris entre 0 et 3.")
    quatre = np.zeros((4, 4), dtype=int)
    for a, b in zip(vrai, predit):
        quatre[int(a), int(b)] += 1
    vn, fp = quatre[0, 0], quatre[0, 1:].sum()
    fn, vp = quatre[1:, 0].sum(), quatre[1:, 1:].sum()
    matrices = {"etats": quatre, "detection": np.array([[vn, fp], [fn, vp]]),
                "polarite": quatre[1:, :]}
    resumes, details = [], []
    for vue, matrice in matrices.items():
        total = matrice.sum()
        debut = 1 if vue == "polarite" else 0
        corrects = 0
        scores = []
        for i, ligne in enumerate(matrice):
            classe = i + debut
            support = ligne.sum()
            annonces = matrice[:, classe].sum()
            correct = ligne[classe]
            corrects += correct
            f1 = ratio(2 * correct, support + annonces)
            if support:
                scores.append(f1)
            details.append(dict(vue=vue, classe=classe, support=support, predictions=annonces,
                                precision=ratio(correct, annonces), rappel=ratio(correct, support),
                                f1=f1, absente=support == 0, petit_effectif=0 < support < 30))
        resume = dict(vue=vue, effectif=total, accuracy=ratio(corrects, total),
                      f1_macro=np.mean(scores) if scores else np.nan)
        if vue == "detection":
            resume.update(vp=vp, fp=fp, fn=fn, vn=vn, omissions=fn, precision=ratio(vp, vp+fp),
                          rappel=ratio(vp, vp+fn), f1=ratio(2*vp, 2*vp+fp+fn))
        resumes.append(resume)
    return resumes, details, matrices


def evaluer(run_id):
    art, rep = config.run_paths("quick", run_id)
    historique = json.loads((rep / "classic/resultats.json").read_text(encoding="utf-8"))
    splits = pd.read_parquet(config.SPLITS)
    ids = pd.read_parquet(config.CLEAN, columns=["experience_id"]).experience_id
    vides = pd.read_parquet(config.SPLITS.with_name("textes_vides.parquet")).experience_id
    if (splits.isna().any().any() or not splits.experience_id.is_unique or not ids.is_unique
            or set(splits.experience_id) != set(ids) - set(vides)
            or set(splits.split) != {"train", "validation", "test"}
            or splits.groupby("group_id").split.nunique().max() != 1):
        raise ValueError("Partitions incompatibles avec la table nettoyée.")
    train, val = charger_mode("quick")
    for nom, table in [("train", train), ("validation", val)]:
        signature = empreinte(json.dumps(table.experience_id.tolist(), ensure_ascii=False))
        if historique["empreinte_" + nom] != signature or historique[nom] != len(table):
            raise ValueError("Échantillon incompatible avec le modèle.")
    if historique["aspects"] != config.ASPECTS or historique["etats"] != config.ASPECT_STATES:
        raise ValueError("Ordre des aspects ou des états incompatible.")
    modele = load_component(art / "classic/aspects.joblib")
    vrai = val[config.ASPECTS].to_numpy()
    predictions = modele.predict(val.texte)
    if predictions.shape != vrai.shape or vrai.shape != (len(val), 5):
        raise ValueError("Forme inattendue des prédictions.")
    dossier = rep / "e08" / uuid4().hex
    dossier.mkdir(parents=True)
    resumes, details, erreurs = [], [], []
    for nom, sortie in [("logistique", predictions), ("toujours_zero", np.zeros_like(vrai))]:
        for j, aspect in enumerate(config.ASPECTS):
            contexte = dict(run_id=run_id, mode="quick", partition="validation", modele=nom, aspect=aspect)
            mesures, classes, matrices = aspect_metrics(vrai[:, j], sortie[:, j])
            resumes.extend(contexte | ligne for ligne in mesures)
            details.extend(contexte | ligne for ligne in classes)
            for vue, matrice in matrices.items():
                observes = vrai[:, j]
                if vue == "detection":
                    observes = (observes > 0).astype(int)
                debut = 1 if vue == "polarite" else 0
                labels = list(range(debut, debut + len(matrice)))
                attendus = [(observes == k).sum() for k in labels]
                if not np.array_equal(matrice.sum(axis=1), attendus):
                    raise ValueError("Effectifs de matrice incohérents.")
                brute = pd.DataFrame(matrice, index=labels).rename_axis("vrai")
                normalisee = brute.div(brute.sum(axis=1).replace(0, np.nan), axis=0)
                prefixe = f"{nom}_{aspect}_{vue}"
                brute.to_csv(dossier / (prefixe + ".csv"))
                normalisee.to_csv(dossier / (prefixe + "_normalisee.csv"))
            if nom == "logistique":
                # Examiner les 20 premières erreurs dans l'ordre stable, sans exporter les récits.
                indices = np.flatnonzero(vrai[:, j] != sortie[:, j])[:20]
                for i in indices:
                    a, b = vrai[i, j], sortie[i, j]
                    motif = "omission" if b == 0 else "faux positif" if a == 0 else "polarité"
                    erreurs.append(dict(aspect=aspect, motif=motif, mots=len(val.texte.iloc[i].split())))
    pd.DataFrame(resumes).to_csv(dossier / "aspect_metrics.csv", index=False)
    pd.DataFrame(details).to_csv(dossier / "aspect_class_metrics.csv", index=False)
    inspection = pd.DataFrame(erreurs, columns=["aspect", "motif", "mots"])
    inspection.groupby(["aspect", "motif"]).mots.agg(["count", "median"]).to_csv(dossier / "inspection.csv")
    print(dossier)
    return dossier


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    evaluer(parser.parse_args().run_id)
