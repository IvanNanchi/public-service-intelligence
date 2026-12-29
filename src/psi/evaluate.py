"""E09. Comparer sur validation, puis ouvrir le test quick une seule fois."""
import argparse
import time
from statistics import median
from uuid import uuid4

import numpy as np
import pandas as pd

from psi import config, manifest
from psi.aspects import aspect_metrics
from psi.dataset import charger_mode, preparer
from psi.model_io import ecrire_json, load_component, mesures


def rapport_global(dossier, version, partition, nom, scores, extras=None):
    contexte = dict(run_id=version, mode="quick", partition=partition, tache="global", modele=nom)
    classes = [contexte | {"classe": c} | scores["par_classe"][c] for c in config.SENTIMENTS]
    pd.DataFrame(classes).to_csv(dossier / f"{nom}_classes.csv", index=False)
    matrice = pd.DataFrame(scores["confusion"], index=config.SENTIMENTS, columns=config.SENTIMENTS)
    matrice.rename_axis("observe").to_csv(dossier / f"{nom}_confusion.csv")
    return contexte | {"accuracy": scores["accuracy"], "f1_macro": scores["f1_macro"],
                      "rappel_neutre": scores["par_classe"]["Neutre"]["recall"]} | (extras or {})


def rapport_aspects(dossier, version, partition, val, modele):
    predictions = modele.predict(val.texte)
    if predictions.shape != (len(val), len(config.ASPECTS)):
        raise ValueError("Nombre de sorties d'aspects inattendu.")
    lignes, details = [], []
    for j, aspect in enumerate(config.ASPECTS):
        contexte = dict(run_id=version, mode="quick", partition=partition, tache="aspects", modele="logistique", aspect=aspect)
        scores, classes, matrices = aspect_metrics(val[aspect], predictions[:, j])
        lignes.extend(contexte | s for s in scores)
        details.extend(contexte | s for s in classes)
        for vue, matrice in matrices.items():
            debut = int(vue == "polarite")
            brute = pd.DataFrame(matrice, index=range(debut, debut + len(matrice)))
            brute.to_csv(dossier / f"{aspect}_{vue}.csv")
            brute.div(brute.sum(axis=1).replace(0, np.nan), axis=0).to_csv(dossier / f"{aspect}_{vue}_normalisee.csv")
    pd.DataFrame(details).to_csv(dossier / "aspect_class_metrics.csv", index=False)
    pd.DataFrame(lignes).to_csv(dossier / "aspect_metrics.csv", index=False)


def predire_un(nom, composant, exemple):
    if nom == "bilstm":
        from psi.bilstm import TextDataset, collate_fn, predire
        reseau, vocab, longueur = composant
        lot = collate_fn([TextDataset(exemple, vocab, longueur)[0]])
        return predire(reseau, [lot], "cpu")
    if nom == "camembert-head":
        import torch
        from psi.camembert import encoder_lot
        tokenizer, reseau = composant
        with torch.no_grad():
            return reseau(**encoder_lot(tokenizer, exemple.texte, "cpu")).logits.argmax(dim=1).tolist()
    return composant.predict(exemple.texte)


def scores_archives(rapport, val):
    # Reconstituer les indicateurs à partir des comptes E06/E07, sans simuler
    # de nouvelles prédictions individuelles. Vérifier leurs marges observées.
    matrice = np.asarray(rapport["mesures"]["confusion"])
    effectifs = np.bincount(val.sentiment, minlength=len(config.SENTIMENTS))
    if not np.array_equal(matrice.sum(axis=1), effectifs):
        raise ValueError("Effectifs de validation différents.")
    vrai, predit = [], []
    for i, ligne in enumerate(matrice):
        for j, n in enumerate(ligne):
            vrai.extend([i] * n)
            predit.extend([j] * n)
    scores = mesures(vrai, predit)
    if not np.isclose(scores["f1_macro"], rapport["mesures"]["f1_macro"]):
        raise ValueError("Score archivé incohérent.")
    return scores


def selectionner(classic, bilstm, camembert):
    import torch
    torch.set_num_threads(2)
    if config.MANIFEST.exists():
        raise FileExistsError("Une sélection active existe déjà.")
    train, val = charger_mode("quick")
    version = "e09-" + uuid4().hex[:12]
    _, rep = config.run_paths("quick", version)
    dossier = rep / "validation"
    dossier.mkdir(parents=True)
    lignes = []
    for famille, run in [("classic", classic), ("bilstm", bilstm), ("camembert-head", camembert)]:
        art, archive = config.run_paths("quick", run)
        r = manifest.lire(archive / famille / "resultats.json")
        if (r["mode"] != "quick" or r["statut"] != "exécuté" or r["classes"] != config.SENTIMENTS
                or r["empreinte_validation"] != manifest.signature(val.experience_id)
                or r["empreinte_train"] != manifest.signature(train.experience_id)):
            raise ValueError("Expérience non comparable.")
        noms = ["majoritaire", "logistique", "svm"] if famille == "classic" else [famille]
        for nom in noms:
            path = art / famille
            if famille == "classic":
                path = path / (nom + ".joblib")
            elif nom == "bilstm":
                path = path / "bilstm.pt"
            composant = load_component(path)
            if famille == "classic":
                scores = mesures(val.sentiment, composant.predict(val.texte))
                if scores["confusion"] != r["modeles"][nom]["confusion"]:
                    raise ValueError("Prédictions différentes du rapport E05.")
            else:
                scores = scores_archives(r, val)
            exemple = val.iloc[:1]
            predire_un(nom, composant, exemple)
            temps = []
            for _ in range(7):
                debut = time.perf_counter()
                predire_un(nom, composant, exemple)
                temps.append(1000 * (time.perf_counter() - debut))
            taille = path.stat().st_size if path.is_file() else sum(p.stat().st_size for p in path.iterdir() if p.is_file())
            extras = dict(source_run=run, latence_ms=median(temps), octets=taille, materiel=r["materiel"],
                          secondes_famille=r["secondes"], origine="recalcul" if famille == "classic" else "matrice archivée vérifiée")
            lignes.append(rapport_global(dossier, version, "validation", nom, scores, extras))
    classement = pd.DataFrame(lignes).sort_values(["f1_macro", "rappel_neutre", "latence_ms"], ascending=[False, False, True])
    classement.to_csv(dossier / "metrics.csv", index=False)
    gagnant = classement.iloc[0].modele
    if gagnant not in ["logistique", "svm"]:
        raise ValueError("Sélection à examiner avant de figer un composant non linéaire.")
    m = manifest.construire(version, classic, gagnant)
    composants = manifest.verifier(m)
    rapport_aspects(dossier, version, "validation", val, composants["aspects"])
    manifest.figer(m)
    print("Sélection figée :", version, gagnant)


def lire_test(lignes):
    # Ce point d'entrée doit toujours être appelé après la création du verrou d'accès.
    source = pd.read_parquet(config.CLEAN, columns=["experience_id", "title", "description", "sentiment"] + config.ASPECTS,
                             filters=[("experience_id", "in", lignes.experience_id.tolist())])
    avis = preparer(source).set_index("experience_id").loc[lignes.experience_id]
    if avis.group_id.tolist() != lignes.group_id.tolist():
        raise ValueError("Les textes ne correspondent plus aux groupes figés.")
    return avis.reset_index()


def finaliser():
    m, composants = manifest.charger()
    _, rep = config.run_paths("quick", m["version"])
    dossier = rep / "test"
    acces = config.REPORTS / "e09_acces_test.json"
    succes = config.REPORTS / "e09_succes_test.json"
    if succes.exists() or acces.exists():
        raise FileExistsError("Accès final déjà enregistré. Consulter les rapports existants.")
    choix = manifest.echantillon(manifest.partitions(), "test")
    dossier.mkdir(parents=True, exist_ok=False)
    trace = {"version": m["version"], "manifest_sha256": manifest.sha(config.MANIFEST),
             "signature_test": manifest.signature(choix.experience_id), "effectif": len(choix)}
    manifest.creer_json(acces, trace)
    val = lire_test(choix)
    scores = mesures(val.sentiment, composants["global"].predict(val.texte))
    ligne = rapport_global(dossier, m["version"], "test", m["composants"]["global"]["modele"], scores)
    pd.DataFrame([ligne]).to_csv(dossier / "metrics.csv", index=False)
    rapport_aspects(dossier, m["version"], "test", val, composants["aspects"])
    global_relu = pd.read_csv(dossier / "metrics.csv")
    aspects_relus = pd.read_csv(dossier / "aspect_metrics.csv")
    if (len(global_relu) != 1 or not np.isclose(global_relu.f1_macro.iloc[0], scores["f1_macro"])
            or len(aspects_relus) != 3 * len(config.ASPECTS)
            or not aspects_relus[aspects_relus.vue == "etats"].effectif.eq(len(choix)).all()):
        raise ValueError("Rapports incomplets après relecture.")
    manifest.creer_json(succes, trace)
    print("Évaluation finale enregistrée :", dossier)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["selection", "test"])
    for famille in ["classic", "bilstm", "camembert"]:
        parser.add_argument("--" + famille)
    args = parser.parse_args()
    if args.action == "selection":
        if not all([args.classic, args.bilstm, args.camembert]):
            parser.error("Spécifier les trois expériences quick.")
        selectionner(args.classic, args.bilstm, args.camembert)
    else:
        finaliser()
