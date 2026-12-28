"""Données FICTIVES : tests fonctionnels uniquement, jamais un benchmark."""
import pandas as pd
from psi import config
from psi.data import COLUMN_MAP
STORY = ("L'agent a été très aimable, mais j'ai attendu deux heures "
         "et le formulaire était incompréhensible.")
def row(i, **changes):
    values = ["Négatif", "Neutre", "Positif"]
    s = values[i % 3]
    words = ["long et confus", "correct sans plus", "rapide et clair"][i % 3]
    base = {
        "experience_id": f"X{i:04d}", "title": f"Démarche fictive {i}",
        "description": f"Accueil {words}, dossier numéro {i}.",
        "sentiment": s,
        **{a: (s if (i + j) % 4 else None)
           for j, a in enumerate(config.ASPECTS)},
        "business_tags": None, "created_date": "2025-01-01",
        "published_date": f"2025-{1 + i % 9:02d}-10",
        "organization": "Organisme fictif", "region": "Région fictive",
        "channel": "Guichet", "status": "Répondu",
        "first_response_date": f"2025-{1 + i % 9:02d}-15"}
    return {**base, **changes}
def fixture_rows(n=240):
    rows = [row(i) for i in range(n)]
    rows[0] = row(0, title="Accueil aimable, attente longue",
                  description=STORY, relationship="Positif",
                  responsiveness="Négatif", simplicity="Négatif",
                  channel="Guichet, Internet")
    rows[1] = row(1, first_response_date=None, status="Publié",
                  accessibility=None)
    
    rows[2] = row(2, first_response_date="2025-03-10")  # délai nul
    # deux versions d'un même identifiant + une copie exacte
    rows.append({**rows[3], "status": "Publié", "first_response_date": None})
    rows.append(dict(rows[4]))
    return rows
def write_fixture(path, n=240):
    inverse = {new: old for old, new in COLUMN_MAP.items()}
    df = pd.DataFrame(fixture_rows(n)).rename(columns=inverse)
    df["Pseudonyme"] = "fictif"  # colonne inutile, à écarter
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep=";", encoding="utf-8-sig", index=False)
def main():
    if config.RAW_CSV.exists():
        raise SystemExit("Un CSV existe déjà : utilise PSI_ROOT=sandbox.")
    write_fixture(config.RAW_CSV)
    print("Fixture fictive écrite :", config.RAW_CSV)
if __name__ == "__main__":
    main()
