"""E02 — Construire une table par expérience et expliquer chaque exclusion."""
import json

import pandas as pd

from psi import config


DATE_COLUMNS = ("created_date", "published_date", "first_response_date")


def channel_table(frame):
    """Associer chaque expérience à chacun de ses canaux distincts."""
    liens = frame[["experience_id", "channel"]].dropna().copy()
    # « Accueil, Téléphone » devient deux lignes portant le même identifiant.
    liens["channel"] = liens["channel"].str.split(",")
    liens = liens.explode("channel", ignore_index=True)
    liens["channel"] = liens["channel"].astype("string").str.strip()
    liens = liens[liens["channel"] != ""]
    return liens.drop_duplicates(ignore_index=True)


def choisir_version(groupe, dates, differences):
    """Renvoie la ligne à garder ou le motif pour lequel le choix est impossible."""
    if not differences:
        # Deux lignes peuvent devenir identiques après le retrait des espaces.
        return groupe.index[0], None
    for colonne in differences:
        if colonne not in ("status", "first_response_date"):
            return None, "contenu contradictoire"

    reponse = dates["first_response_date"]
    publication = dates["published_date"]
    if reponse.nunique() > 1:
        return None, "dates de réponse incompatibles"

    # Si la publication est connue, la réponse doit avoir lieu le même jour ou après.
    avec_reponse = reponse.notna()
    ordre_possible = publication.isna() | (reponse >= publication)
    candidates = groupe[avec_reponse & ordre_possible].drop_duplicates()
    if len(candidates) == 1:
        return candidates.index[0], None
    return None, "aucune version datée univoque"


def separer_versions(avis, dates):
    """Traiter à part les identifiants absents et ceux qui possèdent plusieurs versions."""
    sans_id = avis[avis["experience_id"].isna()].copy()
    sans_id["motif_exclusion"] = "identifiant absent"
    exclusions = [sans_id]

    avec_id = avis.dropna(subset=["experience_id"])
    # Isoler seulement les identifiants à arbitrer. Les autres sont déjà prêts.
    repete = avec_id["experience_id"].duplicated(keep=False)
    versions = avec_id[repete]
    a_garder = list(avec_id[~repete].index)
    decisions = []
    for identifiant, groupe in versions.groupby("experience_id"):
        differences = []
        for colonne in groupe:
            if groupe[colonne].nunique(dropna=False) > 1:
                differences.append(colonne)

        ligne, motif = choisir_version(groupe, dates.loc[groupe.index], differences)
        if motif is None:
            a_garder.append(ligne)
        else:
            exclusions.append(groupe.assign(motif_exclusion=motif))
        decisions.append(dict(experience_id=identifiant, versions=len(groupe),
                              differences=differences, decision=motif or "version retenue"))

    # L'ordre de sortie reste le même si l'on mélange le CSV de départ.
    conflits = pd.concat(exclusions).sort_values(list(avis), ignore_index=True)
    propre = avis.loc[a_garder].sort_values("experience_id")
    return propre, conflits, decisions


def normaliser_textes(source):
    """Enlever les espaces aux extrémités, uniformiser les accents et marquer le vide."""
    avis = source.astype("string")
    for colonne in avis:
        texte = avis[colonne].str.strip().str.normalize("NFC")
        avis[colonne] = texte.replace("", pd.NA)
    return avis


def convertir_dates(avis):
    """Les trois dates sont écrites année-mois-jour. Une date illisible devient manquante."""
    dates = pd.DataFrame(index=avis.index)
    for colonne in DATE_COLUMNS:
        dates[colonne] = pd.to_datetime(avis[colonne], format="%Y-%m-%d", errors="coerce")
    return dates


def ajouter_delai(avis, dates):
    """Calculer le nombre de jours depuis la publication pour chaque expérience retenue."""
    propre = avis.copy()
    for colonne in DATE_COLUMNS:
        propre[colonne] = dates.loc[propre.index, colonne]
    jours = (propre["first_response_date"] - propre["published_date"]).dt.days
    jours[jours < 0] = pd.NA
    propre["response_delay_days"] = jours.astype("Int64")
    return propre.reset_index(drop=True)


def audit_avant(source, avis, dates):
    """Mesurer la qualité des lignes du CSV avant de retirer la moindre copie."""
    invalides = {}
    for colonne in DATE_COLUMNS:
        invalides[colonne] = int(avis[colonne].count() - dates[colonne].count())
    inattendues = {}
    for colonne in ["sentiment"] + config.ASPECTS:
        valeurs = avis[colonne].dropna()
        inconnues = valeurs[~valeurs.isin(config.SENTIMENTS)]
        inattendues[colonne] = inconnues.value_counts().to_dict()
    ids = avis["experience_id"].dropna()
    return {
        "dimensions_avant": list(source.shape),
        "manquantes_avant": source.isna().sum().to_dict(),
        "chaines_vides_ou_blanches": (avis.isna().sum() - source.isna().sum()).to_dict(),
        "copies_strictes_supprimees": int(source.duplicated().sum()),
        "identifiants_repetes_avant": int(ids[ids.duplicated()].nunique()),
        "modalites_inattendues": inattendues,
        "dates_invalides_avant": invalides,
        "chronologie_avant": {
            "publication_avant_redaction": int((dates.published_date < dates.created_date).sum()),
            "reponse_avant_publication": int((dates.first_response_date < dates.published_date).sum()),
            "reponse_avant_redaction": int((dates.first_response_date < dates.created_date).sum()),
        },
    }


def bilan_apres(propre, conflits, decisions):
    """Compter les expériences retenues, les exclusions et les annotations disponibles."""
    couverture = {}
    for aspect in config.ASPECTS:
        nombre = int(propre[aspect].count())
        couverture[aspect] = {"annotations": nombre, "proportion": nombre / len(propre) if len(propre) else None}

    nb_canaux = channel_table(propre).groupby("experience_id").size()
    nb_versions = 0
    for choix in decisions:
        if choix["decision"] == "version retenue":
            nb_versions += choix["versions"] - 1
    uniques = propre["experience_id"].is_unique and propre["experience_id"].notna().all()
    if not uniques:
        raise ValueError("Chaque expérience doit avoir un identifiant unique.")
    return {
        "dimensions_apres": list(propre.shape),
        "manquantes_apres": propre.isna().sum().to_dict(),
        "decisions_versions": decisions,
        "versions_supplementaires_supprimees": nb_versions,
        "experiences_isolees": int(conflits["experience_id"].nunique()),
        "lignes_sans_identifiant": int(conflits["experience_id"].isna().sum()),
        "lignes_isolees": len(conflits),
        "motifs_exclusion": conflits["motif_exclusion"].value_counts().to_dict(),
        "premieres_reponses_datees": int(propre["first_response_date"].count()),
        "delais_valides": int(propre["response_delay_days"].count()),
        "distribution_sentiments": propre["sentiment"].value_counts().to_dict(),
        "couverture_aspects": couverture,
        "experiences_multicanales": int((nb_canaux > 1).sum()),
        "identifiants_uniques": bool(uniques),
    }


def clean_experiences(selected):
    """Le même parcours que dans le notebook 02, pour lancer le nettoyage en une commande."""
    source = selected.reset_index(drop=True)
    textes = normaliser_textes(source)
    dates = convertir_dates(textes)
    rapport = audit_avant(source, textes, dates)

    # La comparaison des copies se fait sur les 17 valeurs d'origine.
    sans_copies = textes[~source.duplicated()]
    retenues, conflits, decisions = separer_versions(sans_copies, dates)
    propre = ajouter_delai(retenues, dates)
    rapport.update(bilan_apres(propre, conflits, decisions))

    supprimees = rapport["copies_strictes_supprimees"] + rapport["versions_supplementaires_supprimees"]
    if len(source) != len(propre) + len(conflits) + supprimees:
        raise ValueError("Le nombre de lignes après nettoyage ne correspond pas à la source.")
    return propre, conflits, rapport


def save_clean(clean, conflicts, report):
    config.CLEAN.parent.mkdir(parents=True, exist_ok=True)
    config.CONFLICTS.parent.mkdir(parents=True, exist_ok=True)
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(config.CLEAN, index=False)
    conflicts.to_parquet(config.CONFLICTS, index=False)
    (config.REPORTS / "quality_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def main():
    clean, conflicts, report = clean_experiences(pd.read_parquet(config.SELECTED))
    save_clean(clean, conflicts, report)
    print(f"{len(clean)} expériences retenues, {len(conflicts)} lignes isolées.")


if __name__ == "__main__":
    main()
