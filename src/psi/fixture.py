"""Petits avis fictifs pour essayer les trois étapes et leurs tests."""
import pandas as pd

from psi import config
from psi.data import COLUMN_MAP


STORY = ("L'agent a été très aimable, mais j'ai attendu deux heures "
         "et le formulaire était incompréhensible.")


def row(i, **changes):
    """Créer un avis. Les champs passés en plus servent à tester un cas particulier."""
    numero_sentiment = i % 3
    sentiment = config.SENTIMENTS[numero_sentiment]
    descriptions = ["long et confus", "correct sans plus", "rapide et clair"]
    mois = 1 + i % 9
    avis = {
        "experience_id": f"X{i:04d}",
        "title": f"Démarche fictive {i}",
        "description": f"Accueil {descriptions[numero_sentiment]}, dossier numéro {i}.",
        "sentiment": sentiment,
    }
    # Laisser régulièrement une annotation vide, comme dans le fichier réel.
    for position, aspect in enumerate(config.ASPECTS):
        avis[aspect] = sentiment
        if (i + position) % 4 == 0:
            avis[aspect] = None

    avis.update({
        "business_tags": None,
        "created_date": "2025-01-01",
        "published_date": f"2025-{mois:02d}-10",
        "organization": "Organisme fictif",
        "region": "Région fictive",
        "channel": "Guichet",
        "status": "Répondu",
        "first_response_date": f"2025-{mois:02d}-15",
    })
    avis.update(changes)
    return avis


def fixture_rows(n=240):
    avis = [row(i) for i in range(n)]
    avis[0] = row(0, title="Accueil aimable, attente longue", description=STORY,
                  relationship="Positif", responsiveness="Négatif", simplicity="Négatif",
                  channel="Guichet, Internet")
    avis[1] = row(1, first_response_date=None, status="Publié", accessibility=None)
    avis[2] = row(2, first_response_date="2025-03-10")  # Réponse le jour même.

    # Ajouter une version sans réponse, puis une copie exacte d'un autre avis.
    ancienne_version = avis[3].copy()
    ancienne_version["status"] = "Publié"
    ancienne_version["first_response_date"] = None
    avis.append(ancienne_version)
    avis.append(avis[4].copy())
    return avis


def write_fixture(path, n=240):
    noms_du_csv = {}
    for nom_initial, nom_final in COLUMN_MAP.items():
        noms_du_csv[nom_final] = nom_initial
    exemple = pd.DataFrame(fixture_rows(n)).rename(columns=noms_du_csv)
    exemple["Pseudonyme"] = "fictif"  # Exemple de colonne à écarter.
    path.parent.mkdir(parents=True, exist_ok=True)
    exemple.to_csv(path, index=False, **config.CSV_OPTIONS)


def main():
    if config.RAW_CSV.exists():
        raise SystemExit("Un CSV existe déjà : utilise PSI_ROOT=sandbox.")
    write_fixture(config.RAW_CSV)
    print("Exemple fictif écrit dans", config.RAW_CSV)


if __name__ == "__main__":
    main()
