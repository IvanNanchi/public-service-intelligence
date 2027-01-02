"""Assembler deux racines autonomes, uniquement sur disque, après contrôle E09."""
import argparse
import csv
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from psi import config, manifest

REPO = Path(__file__).resolve().parents[1]
PSI = REPO / "src/psi"
FAMILLES = ["majoritaire", "logistique", "svm", "bilstm", "camembert-head"]
DIMENSIONS = ["published_date", "organization", "region", "channel"]
BASE = ["run_id", "mode", "partition", "modele"]
MESURES = ["accuracy", "f1_macro", "rappel_neutre", "source_run", "latence_ms", "octets",
           "materiel", "secondes_famille", "origine"]
ASPECT = ["aspect", "vue", "effectif", "accuracy", "f1_macro", "vp", "fp", "fn", "vn",
          "omissions", "precision", "rappel", "f1"]


def copier(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def ecrire(path, texte):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(texte, encoding="utf-8")


def json_local(path, valeur):
    ecrire(path, json.dumps(valeur, ensure_ascii=False, indent=2, allow_nan=False))


def projeter_dashboard(front):
    # Le Parquet de référence a déjà une ligne par expérience. Aucun ID source n'est lu.
    cols = DIMENSIONS + ["sentiment", "first_response_date", "response_delay_days", *config.ASPECTS]
    avis = pd.read_parquet(config.CLEAN, columns=cols).sample(frac=1, random_state=42).reset_index(drop=True)
    avis.insert(0, "experience_id", range(len(avis)))
    present = avis.first_response_date.notna()
    avis["first_response_date"] = present.astype("boolean").where(present)
    path = front / "data/processed/experiences.parquet"
    path.parent.mkdir(parents=True)
    avis.to_parquet(path, index=False)
    groupes = avis.groupby(DIMENSIONS, dropna=False, observed=True).size()
    return {"experiences": len(avis), "combinaisons_uniques": int(groupes.eq(1).sum()),
            "avis_groupes_moins_de_5": int(groupes[groupes < 5].sum())}


def projeter_rapports(front, choix):
    # Ne transférer que les colonnes utilisées par les vues agrégées.
    racine = config.REPORTS
    def tableau(path, colonnes):
        if path.is_file():
            df = pd.read_csv(path, usecols=lambda col: col in colonnes)
            dest = front / "reports" / path.relative_to(racine)
            dest.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(dest, index=False)

    for partition in ["validation", "test"]:
        dossier = racine / choix["mode"] / choix["version"] / partition
        tableau(dossier / "metrics.csv", BASE + MESURES)
        tableau(dossier / "aspect_metrics.csv", BASE + ASPECT)
        for modele in FAMILLES:
            tableau(dossier / f"{modele}_classes.csv", BASE + ["classe", "precision", "recall", "f1-score", "support"])
            tableau(dossier / f"{modele}_confusion.csv", ["observe", *config.SENTIMENTS])

    for mode in ["quick", "smoke"]:
        for path in (racine / mode).glob("*/*/resultats.json"):
            if path.parent.name not in ["classic", "camembert-head", "bilstm"]:
                continue
            archive = manifest.lire(path)
            public = {k: archive[k] for k in ["famille", "train", "validation", "empreinte_validation",
                                               "classes", "materiel", "secondes", "octets"] if k in archive}
            # Les résultats classiques peuvent contenir des exemples et des termes du vocabulaire.
            def stats(valeurs):
                return {k: valeurs[k] for k in ["accuracy", "f1_macro", "confusion", "par_classe"]}
            if "modeles" in archive:
                public["modeles"] = {m: stats(v) for m, v in archive["modeles"].items() if m in FAMILLES}
            elif "mesures" in archive:
                public["mesures"] = stats(archive["mesures"])
            json_local(front / "reports" / path.relative_to(racine), public)
        for path in (racine / mode).glob("*/e08/*/aspect_metrics.csv"):
            tableau(path, BASE + ASPECT)


def assembler(sortie):
    sortie.mkdir(parents=True, exist_ok=False)
    # Contrôle de provenance hors ligne : partitions, historique, chemins autorisés et SHA des poids.
    choix, _ = manifest.charger()
    backend, front = sortie / "backend", sortie / "frontend"
    for role, racine, paquet, modules in [
            ("backend", backend, backend, ["config", "text", "inference", "explain", "manifest", "model_io"]),
            ("frontend", front, front / "app", ["config", "text", "cleaning", "kpi"])]:
        for module in ["__init__", *modules]:
            copier(PSI / (module + ".py"), paquet / "psi" / (module + ".py"))
        for module in ["__init__", "schemas"] + (["main"] if role == "backend" else []):
            copier(REPO / "api" / (module + ".py"), paquet / "api" / (module + ".py"))
        deps = (REPO / "deployment" / role / "requirements.txt").read_text().splitlines()
        versions = (REPO / "constraints-windows.txt").read_text(encoding="utf-8").splitlines()
        pins = dict(v.split("==") for v in versions if "==" in v)
        ecrire(racine / "requirements.txt", "".join(f"{p}=={pins[p]}\n" for p in deps))
        ecrire(racine / ".gitignore", ".venv/\n__pycache__/\n.streamlit/secrets.toml\n.env\n")
    copier(REPO / "deployment/backend/main.py", backend / "main.py")
    ecrire(backend / ".python-version", "3.14\n")
    copier(REPO / "deployment/backend/pyproject.toml", backend / "pyproject.toml")
    copier(config.MANIFEST, backend / "artifacts/manifest.json")
    if manifest.lire(backend / "artifacts/manifest.json") != choix:
        raise ValueError("Le manifeste a changé pendant la préparation.")
    for info in choix["composants"].values():
        dest = backend / info["chemin"]
        copier(config.ROOT / info["chemin"], dest)
        if manifest.sha(dest) != info["sha256"]:
            raise ValueError("Empreinte invalide après copie.")

    for fichier in ["main.py", "commun.py", "api_client.py", "views/dashboard.py", "views/analyse.py",
                    "views/comparaison.py"]:
        copier(REPO / "app" / fichier, front / "app" / fichier)
    ecrire(front / "app/.psi-cloud", "URL HTTPS et clé requises.\n")
    theme = (REPO / ".streamlit/config.toml").read_text(encoding="utf-8").split("[server]")[0]
    ecrire(front / ".streamlit/config.toml", theme)
    copier(REPO / "deployment/frontend/secrets.toml.example", front / ".streamlit/secrets.toml.example")
    # Métadonnées de présentation seulement ; le manifeste d'inférence intégral reste côté serveur.
    metadata = {k: choix[k] for k in ["mode", "version", "echantillons"]}
    metadata["composants"] = {role: {"modele": info["modele"]} for role, info in choix["composants"].items()}
    json_local(front / "artifacts/manifest.json", metadata)
    json_local(front / "artifacts" / choix["mode"] / choix["version"] / "manifest.json", metadata)
    json_local(sortie / "revue-confidentialite.json", projeter_dashboard(front))
    projeter_rapports(front, choix)

    with (sortie / "inventaire.csv").open("w", newline="", encoding="utf-8") as fichier:
        writer = csv.writer(fichier)
        writer.writerow(["destination", "chemin", "octets", "sha256", "sensibilite", "revue"])
        for racine in [backend, front]:
            for path in sorted(racine.rglob("*")):
                if path.is_file():
                    role = {".joblib": "poids et vocabulaire", ".parquet": "projection individuelle",
                            ".csv": "mesures agrégées", ".json": "métadonnées ou mesures"}.get(path.suffix, "code/config")
                    writer.writerow([racine.name, path.relative_to(racine).as_posix(), path.stat().st_size,
                                     manifest.sha(path), role, "à approuver"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nom", default="v1", help="Nom d’un nouveau dossier sous dist/deploy")
    nom = parser.parse_args().nom
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", nom):
        parser.error("Nom de dossier invalide")
    parent = REPO / "dist/deploy"
    parent.mkdir(parents=True, exist_ok=True)
    cible = parent / nom
    if cible.exists():
        parser.error("Dossier existant. Choisissez un autre --nom.")
    with TemporaryDirectory(dir=parent) as tmp:
        travail = Path(tmp) / "preparation"
        assembler(travail)
        travail.rename(cible)
    print(cible.relative_to(REPO), "préparé pour revue locale.")
