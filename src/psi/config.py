"""Configuration commune : chemins, graine, ordres figés."""
import os
from pathlib import Path
# PSI_ROOT permet de travailler dans un bac à sable (données fictives).
ROOT = Path(os.environ.get("PSI_ROOT", Path(__file__).resolve().parents[2]))
RAW_CSV = ROOT / "data" / "raw" / "export-experiences.csv"
SELECTED = ROOT / "data" / "interim" / "selected.parquet"
CONFLICTS = ROOT / "data" / "interim" / "conflicts.parquet"
CLEAN = ROOT / "data" / "processed" / "experiences.parquet"
SPLITS = ROOT / "data" / "processed" / "splits.parquet"
ARTIFACTS = ROOT / "artifacts"
MANIFEST = ARTIFACTS / "manifest.json"
REPORTS = ROOT / "reports"
SEED = 42
CSV_OPTIONS = dict(sep=";", encoding="utf-8-sig")

SENTIMENTS = ["Négatif", "Neutre", "Positif"]           # indices 0, 1, 2
ASPECTS = ["accessibility", "information", "relationship",
           "responsiveness", "simplicity"]              # ordre figé
ASPECT_NAMES = ["Accessibilité", "Information", "Relation",
                "Réactivité", "Simplicité"]
ASPECT_STATES = ["non_identifie", "negatif", "neutre", "positif"]  # 0..3
# À vérifier sur TON export (étape 04) avant tout entraînement.
ASPECT_VALUE_MAP = {"Négatif": 1, "Neutre": 2, "Positif": 3}
# Effectif maximal par partition ; None = tout.
RUN_MODES = {
    "smoke": {"train": 600, "validation": 100, "test": 0},
    "quick": {"train": 16000, "validation": 2000, "test": 2000},
    "full": {"train": None, "validation": None, "test": None},
}


def run_paths(mode: str, run_id: str) -> tuple[Path, Path]:
    """Dossiers propres à une expérience. Le manifeste racine pointera sur la sélection."""
    import re
    if mode not in RUN_MODES or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_id):
        raise ValueError("Mode ou identifiant invalide")
    return ARTIFACTS / mode / run_id, REPORTS / mode / run_id
