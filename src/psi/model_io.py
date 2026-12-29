"""Dossiers d'expérience, mesures de validation et rechargement local."""
import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from psi import config


class ModelUnavailable(FileNotFoundError):
    """Le composant demandé n'existe pas dans cette expérience."""


def ecrire_json(path, contenu):
    path.write_text(json.dumps(contenu, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def mesures(cibles, predictions):
    classes = list(range(len(config.SENTIMENTS)))
    return {
        "accuracy": float(accuracy_score(cibles, predictions)),
        "f1_macro": float(f1_score(cibles, predictions, labels=classes, average="macro", zero_division=0)),
        "par_classe": classification_report(cibles, predictions, labels=classes,
                                            target_names=config.SENTIMENTS, output_dict=True, zero_division=0),
        "confusion": confusion_matrix(cibles, predictions, labels=classes).tolist(),
    }


def nouvelle_experience(mode, famille, train, validation, parametres):
    """Un nouveau dossier à chaque lancement, même pour les mêmes paramètres."""
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    artefacts, rapports = config.run_paths(mode, run_id)
    artefacts = artefacts / famille
    rapports = rapports / famille
    artefacts.mkdir(parents=True, exist_ok=False)
    rapports.mkdir(parents=True, exist_ok=False)
    versions = {"python": sys.version.split()[0]}
    for logiciel in ["pandas", "numpy", "scikit-learn", "joblib", "torch", "transformers", "sentencepiece"]:
        try:
            versions[logiciel] = version(logiciel)
        except PackageNotFoundError:
            pass
    from psi.text import empreinte
    rapport = {
        "mode": mode, "run_id": run_id, "famille": famille, "graine": config.SEED,
        "train": len(train), "validation": len(validation), "parametres": parametres,
        "empreinte_train": empreinte(json.dumps(train.experience_id.tolist(), ensure_ascii=False)),
        "empreinte_validation": empreinte(json.dumps(validation.experience_id.tolist(), ensure_ascii=False)),
        "classes": config.SENTIMENTS, "aspects": config.ASPECTS, "etats": config.ASPECT_STATES,
        "versions": versions, "materiel": platform.processor(), "systeme": platform.system(),
        "statut": "en cours",
    }
    ecrire_json(rapports / "resultats.json", rapport)
    return artefacts, rapports, rapport


def terminer(artefacts, rapports, rapport, debut, statut="exécuté"):
    rapport["statut"] = statut
    rapport["secondes"] = round(time.perf_counter() - debut, 2)
    rapport["octets"] = sum(p.stat().st_size for p in artefacts.rglob("*") if p.is_file())
    ecrire_json(rapports / "resultats.json", rapport)
    print(rapport["famille"], rapport["mode"], statut, rapport["run_id"], flush=True)


def load_component(path):
    """Charger un artefact local du projet. Les dépendances neuronales restent facultatives."""
    path = Path(path)
    if not path.exists():
        raise ModelUnavailable(f"Composant local absent : {path.name}")
    if path.suffix == ".joblib":
        return joblib.load(path)
    if path.suffix == ".pt":
        from psi.bilstm import charger
        return charger(path)
    if path.is_dir() and (path / "config.json").exists():
        from psi.camembert import charger_local
        return charger_local(path)
    raise ModelUnavailable(f"Composant non reconnu : {path.name}")
