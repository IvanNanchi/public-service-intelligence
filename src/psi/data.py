"""E01. Lire le CSV, décrire ses colonnes et enregistrer la sélection."""
import argparse
from pathlib import Path

import pandas as pd
from psi import config


# Ce tableau contient des explications écrites à la main. Les nombres sont calculés sur l'export.
COLONNES = pd.read_csv(Path(__file__).with_name("colonnes.csv"), keep_default_na=False)
RETENUES = COLONNES[COLONNES["nom_final"] != ""]
COLUMN_MAP = dict(zip(RETENUES["nom_initial"], RETENUES["nom_final"]))

# Lire les identifiants comme du texte préserve leurs zéros initiaux.
# Une cellule vide est manquante. Les mots comme « NA » restent du texte.
LECTURE = dict(config.CSV_OPTIONS, dtype="string", keep_default_na=False, na_values=[""])


def check_header(path):
    noms = list(pd.read_csv(path, nrows=0, **config.CSV_OPTIONS).columns)
    manquantes = [nom for nom in COLUMN_MAP if nom not in noms]
    if manquantes:
        raise ValueError("Colonnes manquantes : " + ", ".join(manquantes))
    return noms


def selectionner(source):
    """Prendre les 17 colonnes dans l'ordre du dictionnaire, puis les renommer."""
    colonnes = list(COLUMN_MAP)
    return source[colonnes].rename(columns=COLUMN_MAP)


def inventaire(source):
    """Une ligne du rapport pour chaque colonne du CSV, dans son ordre d'origine."""
    fiches = COLONNES.set_index("nom_initial").reindex(source.columns)
    rapport = pd.DataFrame(index=source.columns)
    rapport["nom_final"] = fiches["nom_final"]
    rapport["type_lecture"] = "string"
    rapport["decision"] = "exclure"
    rapport.loc[rapport.index.isin(COLUMN_MAP), "decision"] = "conserver"
    rapport["justification"] = fiches["description"].fillna("Variable hors de la sélection du projet.")
    rapport["lignes"] = len(source)

    # Une chaîne composée d'espaces est aussi une case vide.
    manquantes = []
    for nom in source:
        vides = source[nom].str.strip().replace("", pd.NA)
        manquantes.append(vides.isna().sum())
    rapport["manquantes"] = manquantes
    rapport["taux_remplissage"] = (len(source) - rapport["manquantes"]) / len(source)
    rapport["memoire_octets"] = source.memory_usage(index=False, deep=True)
    return rapport.rename_axis("nom_initial").reset_index()


def data_dictionary(df):
    """Compléter les fiches des variables retenues avec les mesures de la sélection."""
    dictionnaire = RETENUES.copy()
    dictionnaire["type"] = "string"
    for ligne, nom in dictionnaire["nom_final"].items():
        valeurs = df[nom].str.strip().replace("", pd.NA)
        dictionnaire.loc[ligne, "type"] = str(df[nom].dtype)
        dictionnaire.loc[ligne, "manquantes"] = valeurs.isna().sum()
        dictionnaire.loc[ligne, "taux_remplissage"] = valeurs.notna().mean()
    ordre = ["nom_initial", "nom_final", "type", "description", "role", "manquantes", "taux_remplissage", "regle"]
    dictionnaire["manquantes"] = dictionnaire["manquantes"].astype(int)
    return dictionnaire[ordre]


def save_selection(selected, audit):
    if list(selected.columns) != list(COLUMN_MAP.values()) or len(selected) != audit["lignes"].iloc[0]:
        raise ValueError("Vérifier le nombre de lignes et les noms des colonnes sélectionnées.")
    config.SELECTED.parent.mkdir(parents=True, exist_ok=True)
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    selected.to_parquet(config.SELECTED, index=False)
    audit.to_csv(config.REPORTS / "column_audit.csv", index=False)
    data_dictionary(selected).to_csv(config.REPORTS / "data_dictionary.csv", index=False)


# Ces deux raccourcis permettent aussi de travailler par blocs sur une machine plus petite.
def load_selected(path, chunksize=None):
    check_header(path)
    if chunksize is None:
        source = pd.read_csv(path, usecols=list(COLUMN_MAP), **LECTURE)
    else:
        with pd.read_csv(path, chunksize=chunksize, usecols=list(COLUMN_MAP), **LECTURE) as blocs:
            source = pd.concat(blocs, ignore_index=True)
    return selectionner(source)


def audit_source(path, chunksize=10_000):
    check_header(path)
    with pd.read_csv(path, chunksize=chunksize, **LECTURE) as blocs:
        rapport = inventaire(next(blocs))
        compteurs = ["lignes", "manquantes", "memoire_octets"]
        for bloc in blocs:
            rapport[compteurs] += inventaire(bloc)[compteurs]
    rapport["taux_remplissage"] = (rapport["lignes"] - rapport["manquantes"]) / rapport["lignes"]
    return rapport


def main():
    parser = argparse.ArgumentParser(description="E01 — Vérifier ou sélectionner les données")
    parser.add_argument("--select", action="store_true", help="Enregistrer la sélection et les rapports")
    args = parser.parse_args()
    if not config.RAW_CSV.is_file():
        parser.error(f"Place le CSV dans {config.RAW_CSV} ou définis PSI_ROOT.")
    print(len(check_header(config.RAW_CSV)), "colonnes disponibles,", len(COLUMN_MAP), "retenues.")
    if args.select:
        source = pd.read_csv(config.RAW_CSV, **LECTURE)
        save_selection(selectionner(source), inventaire(source))


if __name__ == "__main__":
    main()
