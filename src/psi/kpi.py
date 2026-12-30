"""E03 — Indicateurs calculés sur les expériences et les annotations publiées."""
import pandas as pd

from psi import config
from psi.cleaning import channel_table


def ratio(numerator, denominator):
    """Une proportion sans dénominateur est indéfinie, même si le numérateur vaut zéro."""
    if denominator == 0:
        return float("nan")
    return numerator / denominator


def apply_filters(frame, *, start=None, end=None, organization=None, region=None, channel=None, liens=None):
    """Chaque filtre réduit le tableau obtenu à l'étape précédente."""
    avis = frame
    if start is not None:
        avis = avis[avis["published_date"] >= pd.Timestamp(start)]
    if end is not None:
        avis = avis[avis["published_date"] < pd.Timestamp(end).normalize() + pd.Timedelta(days=1)]
    if organization:
        avis = avis[avis["organization"].isin(organization)]
    if region:
        avis = avis[avis["region"].isin(region)]
    if channel:
        if liens is None:
            liens = channel_table(avis)
        ids = liens.loc[liens["channel"].isin(channel), "experience_id"]
        avis = avis[avis["experience_id"].isin(ids)]
    return avis


def summary(frame):
    """Compter les expériences, puis diviser chaque effectif par le total."""
    avis = frame.drop_duplicates("experience_id")
    total = len(avis)
    # Une comparaison donne vrai ou faux pour chaque avis. sum() compte les vrais.
    negatifs = int((avis["sentiment"] == "Négatif").sum())
    neutres = int((avis["sentiment"] == "Neutre").sum())
    positifs = int((avis["sentiment"] == "Positif").sum())
    reponses = int(avis["first_response_date"].count())
    delais = avis["response_delay_days"].dropna()
    mediane = float("nan")
    if len(delais) > 0:
        mediane = float(delais.median())
    return {
        "n": total,
        "negative": negatifs, "negative_share": ratio(negatifs, total),
        "neutral": neutres, "neutral_share": ratio(neutres, total),
        "positive": positifs, "positive_share": ratio(positifs, total),
        "answered": reponses, "answered_share": ratio(reponses, total),
        "n_delays": len(delais), "median_delay": mediane,
    }


def aspect_table(frame):
    """La couverture porte sur tous les avis. La part négative porte sur les avis annotés."""
    avis = frame.drop_duplicates("experience_id")
    lignes = []
    for colonne, nom in zip(config.ASPECTS, config.ASPECT_NAMES):
        notes = avis[colonne].dropna()
        negatives = int((notes == "Négatif").sum())
        lignes.append({
            "aspect": nom, "n": len(avis), "annotated": len(notes),
            "annotation_rate": ratio(len(notes), len(avis)),
            "negative": negatives, "neutral": int((notes == "Neutre").sum()),
            "positive": int((notes == "Positif").sum()), "negative_share": ratio(negatives, len(notes)),
        })
    return pd.DataFrame(lignes)


def cooccurrences(frame):
    """Une case = nombre de témoignages où les deux aspects sont renseignés ou négatifs."""
    notes = frame.drop_duplicates("experience_id")[config.ASPECTS].copy()
    notes.columns = config.ASPECT_NAMES
    presents = notes.notna()
    negatifs = notes == "Négatif"

    ensemble = pd.DataFrame(0, index=notes.columns, columns=notes.columns)
    ensemble_negatif = ensemble.copy()
    for premier in notes.columns:
        for second in notes.columns:
            ensemble.loc[premier, second] = (presents[premier] & presents[second]).sum()
            ensemble_negatif.loc[premier, second] = (negatifs[premier] & negatifs[second]).sum()
    return ensemble, ensemble_negatif


def group_table(frame, dimension, min_n=30):
    """Calculer les mêmes mesures pour chaque organisme, région ou canal."""
    avis = frame.drop_duplicates("experience_id").copy()
    if dimension == "channel":
        # Un avis peut participer une fois à chacun de ses canaux.
        avis = avis.drop(columns="channel").merge(channel_table(frame), on="experience_id")
    avis["negatif"] = avis["sentiment"] == "Négatif"
    groupes = avis.groupby(dimension, dropna=False)
    tableau = pd.DataFrame()
    tableau["n"] = groupes.size()
    tableau["negative"] = groupes["negatif"].sum()
    tableau["answered"] = groupes["first_response_date"].count()
    tableau["n_delays"] = groupes["response_delay_days"].count()
    tableau["median_delay"] = groupes["response_delay_days"].median()
    tableau["negative_share"] = tableau["negative"] / tableau["n"]
    tableau["small_sample"] = tableau["n"] < min_n
    return tableau.sort_values("n", ascending=False, kind="stable")


def text_lengths(frame):
    """Mesurer la longueur des descriptions en caractères et en mots séparés par des blancs."""
    textes = frame.dropna(subset=["description"])[["sentiment", "description"]].copy()
    textes["caractères"] = textes["description"].str.len()
    # Compter un récit à la fois pour éviter de garder tous les mots en mémoire.
    nombres_de_mots = []
    for description in textes["description"]:
        nombres_de_mots.append(len(description.split()))
    textes["mots"] = nombres_de_mots
    return textes.groupby("sentiment", dropna=False)[["caractères", "mots"]].agg(["count", "mean", "median"])


def indicateurs_periode(avis):
    """Calcul commun à un mois ou à trois mois de publications."""
    lignes = []
    for sentiment in config.SENTIMENTS:
        nombre = int((avis["sentiment"] == sentiment).sum())
        lignes.append([sentiment, len(avis), nombre, len(avis)])
    for colonne, nom in zip(config.ASPECTS, config.ASPECT_NAMES):
        notes = avis[colonne].dropna()
        lignes.append([nom, len(avis), int((notes == "Négatif").sum()), len(notes)])

    tableau = pd.DataFrame(lignes, columns=["indicateur", "volume", "numerateur", "denominateur"])
    # Quand aucune annotation n'est présente, 0 / 0 donne une proportion manquante.
    tableau["proportion"] = tableau["numerateur"] / tableau["denominateur"]
    return tableau


def monthly(frame):
    """Regrouper les avis par mois de publication."""
    tableaux = []
    mois_publication = frame["published_date"].dt.to_period("M")
    for mois, avis in frame.groupby(mois_publication):
        tableau = indicateurs_periode(avis)
        tableau.insert(0, "mois", mois)
        tableaux.append(tableau)
    if not tableaux:
        return pd.DataFrame(columns=["mois", "indicateur", "volume", "numerateur", "denominateur", "proportion"])
    return pd.concat(tableaux, ignore_index=True)


def recent_change(frame, window=3, couverture=None, bornes=None):
    """Comparer les deux dernières périodes complètes de même durée."""
    dates = (frame["published_date"] if couverture is None else couverture).dropna()
    if dates.empty:
        return None

    # Exemple : si la dernière publication est le 24 décembre, le dernier
    # mois complet est novembre. Si elle est le 31, décembre peut être inclus.
    debut, fin = dates.min(), dates.max()
    if bornes is not None:
        debut = max(debut, pd.Timestamp(bornes[0]))
        fin = min(fin, pd.Timestamp(bornes[1]))
    dernier = fin.to_period("M")
    if not fin.is_month_end:
        dernier -= 1
    premier = dernier - (2 * window - 1)
    if debut > premier.start_time:
        return None
    mois_publication = frame["published_date"].dt.to_period("M")
    mois_couverts = dates.dt.to_period("M").unique()
    for mois in pd.period_range(premier, dernier, freq="M"):
        if mois not in mois_couverts:
            return None

    tableaux = []
    for debut in [premier, premier + window]:
        fin = debut + window - 1
        avis = frame[mois_publication.between(debut, fin)]
        tableau = indicateurs_periode(avis)
        tableau.insert(0, "debut", str(debut))
        tableau.insert(1, "fin", str(fin))
        tableaux.append(tableau)
    return pd.concat(tableaux, ignore_index=True)


if __name__ == "__main__":
    print(pd.Series(summary(pd.read_parquet(config.CLEAN))).to_string())
