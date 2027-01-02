"""Point d’entrée ASGI du contexte autonome."""
import os
from pathlib import Path

os.environ.setdefault("PSI_ROOT", str(Path(__file__).resolve().parent))
os.environ["PSI_CLOUD"] = "1"

from api.main import app
