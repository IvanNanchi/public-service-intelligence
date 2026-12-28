"""Étape 01 : lecture des 17 colonnes utiles, sans toucher à la source."""
import pandas as pd
from psi import config


COLUMN_MAP = {
    "ID expérience": "experience_id",
    "Titre": "title",
    "Description": "description",
    "Ressenti usager": "sentiment",
    "Accessibilité": "accessibility",
    "Information/Explication": "information",
    "Relation": "relationship",
    "Réactivité": "responsiveness",
    "Simplicité/Complexité": "simplicity",
    "Tags Métiers": "business_tags",
    "Écrit le": "created_date",
    "Date de publication": "published_date",
    "Intitulé Typologie 1": "organization",
    "Intitulé région usager": "region",
    "Canaux Typologie 1": "channel",
    "Statut de l'expérience": "status",
    "Date de premiere réponse": "first_response_date"
}
CSV_OPTIONS = {"sep": ";", "encoding": "utf-8-sig"}


def check_header(path):
    header = list(pd.read_csv(path, nrows=0, **CSV_OPTIONS).columns)
    missing = [c for c in COLUMN_MAP if c not in header]
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing!r}\nEn-tête lu : {header!r}")
    return header


def load_selected(path, chunksize=None):
    check_header(path)
    options = dict(CSV_OPTIONS, usecols=list(COLUMN_MAP), dtype="string")
    if chunksize:  # variante si la mémoire manque pendant la lecture
        df = pd.concat(pd.read_csv(path, chunksize=chunksize, **options),
                       ignore_index=True)
    else:
        df = pd.read_csv(path, **options)
    return df[list(COLUMN_MAP)].rename(columns=COLUMN_MAP)


def data_dictionary(df):
    roles = {"title": "entrée", "description": "entrée", "sentiment": "cible",
             "experience_id": "clé", "business_tags": "extension"}
    roles.update({a: "cible" for a in config.ASPECTS})
    source = {new: old for old, new in COLUMN_MAP.items()}
    return pd.DataFrame([{
        "nom_initial": source[c], "nom_final": c, "type": str(df[c].dtype),
        "role": roles.get(c, "traçabilité/pilotage"),
        "taux_remplissage": round(float(df[c].notna().mean()), 4),
        "regle": "absence conservée, espaces et Unicode normalisés",
    } for c in df.columns])


def main():
    import argparse
    parser = argparse.ArgumentParser(description="E01 — Contrôle de l’export Services Publics+")
    parser.add_argument("--select", action="store_true", help="Créer le Parquet et le dictionnaire")
    args = parser.parse_args()
    if not config.RAW_CSV.is_file():
        parser.error(f"Place le CSV dans {config.RAW_CSV} ou définis PSI_ROOT.")
    header = check_header(config.RAW_CSV)
    print(f"{len(header)} colonnes brutes, {len(COLUMN_MAP)} retenues.")
    if not args.select:
        return
    selected = load_selected(config.RAW_CSV)
    config.SELECTED.parent.mkdir(parents=True, exist_ok=True)
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    selected.to_parquet(config.SELECTED, index=False)
    data_dictionary(selected).to_csv(config.REPORTS / "data_dictionary.csv", index=False)
    print(f"{len(selected):,} lignes sélectionnées dans {config.SELECTED}")


if __name__ == "__main__":
    main()
