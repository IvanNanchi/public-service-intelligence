"""E04. Figer les groupes puis charger les mêmes exemples pour chaque modèle."""
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from psi import config
from psi.cleaning import channel_table
from psi.data import COLUMN_MAP
from psi.model_io import ecrire_json
from psi.text import MOTS_PUBLICS, build_text, empreinte, groupe_texte


CIBLES = ["sentiment"] + config.ASPECTS


def preparer(source):
    avis = source[["experience_id", "title", "description"] + CIBLES].copy()
    ids = avis["experience_id"]
    if ids.isna().any() or (ids.str.strip() == "").any() or not ids.is_unique:
        raise ValueError("Identifiant vide ou répété dans les données nettoyées.")
    avis["texte"] = [build_text(t, d) for t, d in zip(avis.title, avis.description)]
    for colonne in CIBLES:
        valeurs = avis[colonne]
        if colonne == "sentiment":
            codes = valeurs.map(dict(zip(config.SENTIMENTS, range(len(config.SENTIMENTS)))))
        else:
            codes = valeurs.map(config.ASPECT_VALUE_MAP)
            codes = codes.mask(valeurs.isna(), 0)
        if codes.isna().any():
            raise ValueError(f"Modalité absente ou inconnue dans {colonne} : {codes.isna().sum()} lignes.")
        avis[colonne] = codes.astype(int)
    avis["group_id"] = avis["texte"].map(groupe_texte)
    return avis.drop(columns=["title", "description"])


def repartir(avis):
    lignes = avis.sort_values("experience_id").reset_index(drop=True)
    premier = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=config.SEED)
    train, reste = next(premier.split(lignes, groups=lignes.group_id))
    reserve = lignes.iloc[reste]
    second = GroupShuffleSplit(n_splits=1, test_size=.5, random_state=config.SEED)
    validation, test = next(second.split(reserve, groups=reserve.group_id))
    partitions = lignes[["experience_id", "group_id"]].copy()
    partitions["split"] = ""
    partitions.loc[train, "split"] = "train"
    # Les indices du second tirage sont relatifs au reliquat.
    partitions.loc[reste[validation], "split"] = "validation"
    partitions.loc[reste[test], "split"] = "test"
    if partitions.groupby("group_id").split.nunique().max() != 1 or (partitions.split == "").any():
        raise ValueError("Partitions incomplètes ou groupes partagés.")
    return partitions


def figer(table, chemin):
    """Publier un Parquet complet une seule fois. Un fichier incompatible est conservé."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    if not chemin.exists():
        with NamedTemporaryFile(dir=chemin.parent, delete=False) as fichier:
            temporaire = Path(fichier.name)
        try:
            table.to_parquet(temporaire, index=False)
            try:
                os.link(temporaire, chemin)
            except FileExistsError:
                pass  # Une autre exécution vient de publier le fichier.
        finally:
            temporaire.unlink(missing_ok=True)
    ancien = pd.read_parquet(chemin).sort_values("experience_id").reset_index(drop=True)
    attendu = table.sort_values("experience_id").reset_index(drop=True)
    if not ancien.equals(attendu):
        raise ValueError(f"Conflit avec {chemin.name} : fichier existant conservé.")


def charger_mode(mode):
    """Ne lire pour l'apprentissage que des expériences de train et de validation."""
    splits = pd.read_parquet(config.SPLITS)
    jeux = []
    for nom in ["train", "validation"]:
        partie = splits[splits.split == nom].copy()
        partie["ordre"] = partie.experience_id.map(empreinte)
        partie = partie.sort_values(["ordre", "experience_id"])
        limite = config.RUN_MODES[mode][nom]
        if limite is not None:
            partie = partie.head(limite)
        colonnes = ["experience_id", "title", "description"] + CIBLES
        source = pd.read_parquet(config.CLEAN, columns=colonnes,
                                 filters=[("experience_id", "in", partie.experience_id.tolist())])
        avis = preparer(source).set_index("experience_id").reindex(partie.experience_id)
        if avis.group_id.tolist() != partie.group_id.tolist():
            raise ValueError("Les partitions ne correspondent plus aux textes nettoyés.")
        jeux.append(avis.reset_index())
    return jeux[0], jeux[1]


def analyser_train(train):
    """Compter les termes sur le train. Seul un lexique métier fermé est publiable."""
    mots = Counter()
    paires = Counter()
    longueurs = []
    for texte in train.texte:
        tokens = texte.casefold().split()
        longueurs.append(len(tokens))
        precedent = ""
        for token in tokens:
            token = token.strip(".,;:!?()[]«»")
            if token in MOTS_PUBLICS:
                mots[token] += 1
                if precedent in MOTS_PUBLICS:
                    paires[precedent + " " + token] += 1
            precedent = token
    return {"longueurs_mots": pd.Series(longueurs).describe(percentiles=[.5, .95, .99]).to_dict(),
            "unigrammes_metier": mots.most_common(15), "bigrammes_metier": paires.most_common(15)}


def main():
    source = pd.read_parquet(config.CLEAN)
    attendues = list(COLUMN_MAP.values()) + ["response_delay_days"]
    if set(attendues) - set(source):
        raise ValueError("Schéma incomplet dans experiences.parquet.")
    avis = preparer(source)
    vides = avis.texte == ""
    eligibles = avis[~vides]
    splits = repartir(eligibles)
    if not splits.equals(repartir(eligibles.sample(frac=1, random_state=config.SEED))):
        raise ValueError("Découpage instable après permutation.")
    figer(splits, config.SPLITS)
    figer(avis.loc[vides, ["experience_id"]], config.SPLITS.with_name("textes_vides.parquet"))

    etiquettes = eligibles.groupby("group_id")[CIBLES].nunique()
    valides = eligibles.merge(splits, on=["experience_id", "group_id"], validate="one_to_one")
    couverture = {}
    for nom, partie in valides.groupby("split"):
        couverture[nom] = {}
        for colonne in CIBLES:
            taille = len(config.SENTIMENTS) if colonne == "sentiment" else len(config.ASPECT_STATES)
            compte = partie[colonne].value_counts().reindex(range(taille), fill_value=0)
            couverture[nom][colonne] = compte.to_dict()
    canaux = channel_table(source).groupby("experience_id").size()
    rapport = {
        "graine": config.SEED, "dimensions_source": list(source.shape),
        "distribution_source": source.sentiment.value_counts().to_dict(),
        "multicanales": int((canaux >= 2).sum()), "vides": int(vides.sum()),
        "repetitions_brutes": int(source.duplicated(["title", "description"]).sum()),
        "repetitions_texte_fidele": int(eligibles.texte.duplicated().sum()),
        "repetitions_groupe": int(eligibles.group_id.duplicated().sum()),
        "groupes_divergents": int((etiquettes > 1).any(axis=1).sum()),
        "divergences_par_cible": (etiquettes > 1).sum().to_dict(),
        "effectifs": splits.split.value_counts().to_dict(), "couverture": couverture,
        "groupes": int(splits.group_id.nunique()), "groupes_partages": 0, "permutation_verifiee": True,
        "empreinte_partitions": empreinte(splits.to_csv(index=False, lineterminator="\n")),
        "analyse_train": analyser_train(valides[valides.split == "train"]),
    }
    sortie = config.REPORTS / "e04" / uuid4().hex
    sortie.mkdir(parents=True)
    ecrire_json(sortie / "partitions.json", rapport)
    print(json.dumps(rapport["effectifs"]), "groupes partagés : 0", flush=True)


if __name__ == "__main__":
    main()
