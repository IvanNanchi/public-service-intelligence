"""E09. Conserver une sélection versionnée et contrôler ses composants locaux."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from psi import config
from psi.model_io import load_component
from psi.text import empreinte


def lire(path):
    return json.loads(path.read_text(encoding="utf-8"))


def creer_json(path, contenu):
    # Le mode x refuse tout écrasement, y compris entre deux processus.
    with path.open("x", encoding="utf-8") as fichier:
        json.dump(contenu, fichier, indent=2, ensure_ascii=False, allow_nan=False)


def sha(path):
    with path.open("rb") as fichier:
        return hashlib.file_digest(fichier, "sha256").hexdigest()


def signature(ids):
    return empreinte(json.dumps(list(ids), ensure_ascii=False))


def partitions():
    table = pd.read_parquet(config.SPLITS)
    if (table.isna().any().any() or not table.experience_id.is_unique
            or set(table.split) != {"train", "validation", "test"}
            or table.groupby("group_id").split.nunique().max() != 1):
        raise ValueError("Identifiants ou groupes incompatibles dans les partitions.")
    return table


def echantillon(table, partition):
    partie = table[table.split == partition].copy()
    partie["ordre"] = partie.experience_id.map(empreinte)
    return partie.sort_values(["ordre", "experience_id"]).head(config.RUN_MODES["quick"][partition])


def construire(version, run, global_nom):
    art, rep = config.run_paths("quick", run)
    apprentissage = lire(rep / "classic/resultats.json")
    table = partitions()
    m = {"schema": 1, "version": version, "mode": "quick", "graine": config.SEED,
         "splits_sha256": sha(config.SPLITS), "classes": config.SENTIMENTS, "aspects": config.ASPECTS,
         "etats": config.ASPECT_STATES, "preparation": "psi.text.build_text + TF-IDF inclus dans chaque pipeline",
         "versions": apprentissage["versions"], "effectifs_reserves": table.split.value_counts().to_dict(),
         "echantillons": {}, "composants": {}}
    for nom in ["train", "validation", "test"]:
        ids = echantillon(table, nom).experience_id
        m["echantillons"][nom] = {"n": len(ids), "signature": signature(ids)}
        if nom != "test" and (signature(ids) != apprentissage["empreinte_" + nom] or len(ids) != apprentissage[nom]):
            raise ValueError("L'expérience sélectionnée utilise une autre partition.")
    for role, nom in [("global", global_nom), ("aspects", "aspects")]:
        path = art / "classic" / (nom + ".joblib")
        m["composants"][role] = dict(modele=nom, run_id=run, chemin=path.relative_to(config.ROOT).as_posix(), sha256=sha(path))
    return m


def verifier_entete(m):
    if (m["schema"] != 1 or m["mode"] != "quick" or m["graine"] != config.SEED
            or m["classes"] != config.SENTIMENTS or m["etats"] != config.ASPECT_STATES
            or m["aspects"] != config.ASPECTS or set(m["composants"]) != {"global", "aspects"}):
        raise ValueError("Manifeste, mode ou classes incompatibles.")


def verifier(m):
    verifier_entete(m)
    if sha(config.SPLITS) != m["splits_sha256"]:
        raise ValueError("Empreinte des partitions incompatible.")
    table = partitions()
    if m["effectifs_reserves"] != table.split.value_counts().to_dict():
        raise ValueError("Effectifs de partition incompatibles.")
    for nom in ["train", "validation", "test"]:
        ids = echantillon(table, nom).experience_id
        if not len(ids) or m["echantillons"][nom] != {"n": len(ids), "signature": signature(ids)}:
            raise ValueError("Échantillon incompatible.")
    return charger_composants(m)


def charger_composants(m):
    """Recharger les pipelines vérifiés sans ouvrir les jeux de données."""
    composants = {}
    for role, info in m["composants"].items():
        art, _ = config.run_paths("quick", info["run_id"])
        path = (config.ROOT / info["chemin"]).resolve()
        noms = ["logistique", "svm"] if role == "global" else ["aspects"]
        if info["modele"] not in noms or path != (art / "classic" / (info["modele"] + ".joblib")).resolve():
            raise ValueError("Chemin incompatible avec le rôle du composant.")
        if sha(path) != info["sha256"]:
            raise ValueError("Empreinte du modèle incompatible.")
        modele = load_component(path)
        # Recharger le pipeline entier et éprouver ses sorties avant tout accès au test.
        modele["tfidf"].get_feature_names_out()
        sortie = modele.predict(["Une démarche fictive."])
        classes = modele["modele"].classes_
        if role == "global":
            compatible = sortie.shape == (1,) and np.array_equal(classes, range(len(config.SENTIMENTS)))
        else:
            compatible = (sortie.shape == (1, len(config.ASPECTS)) and len(classes) == len(config.ASPECTS)
                          and all(np.array_equal(c, range(len(config.ASPECT_STATES))) for c in classes))
        if not compatible:
            raise ValueError("Sorties incompatibles avec les classes annoncées.")
        composants[role] = modele
    return composants


def figer(m):
    verifier(m)
    art, _ = config.run_paths("quick", m["version"])
    art.mkdir(parents=True, exist_ok=True)
    historique = art / "manifest.json"
    creer_json(historique, m)
    # Publication exclusive d'un fichier complet, en conservant son historique.
    temporaire = art / "activation.tmp"
    creer_json(temporaire, m)
    try:
        os.link(temporaire, config.MANIFEST)
    finally:
        temporaire.unlink(missing_ok=True)


def charger():
    m = lire(config.MANIFEST)
    art, _ = config.run_paths("quick", m["version"])
    if m != lire(art / "manifest.json"):
        raise ValueError("Le manifeste actif diffère de la version figée.")
    return m, verifier(m)
