"""Lectures locales mises en cache et conventions d’affichage des trois pages."""
import json

import pandas as pd
import streamlit as st
from psi import config
from psi.cleaning import channel_table

BLEU = "#2558a5"
COULEURS = {"Négatif": "#aa3341", "Positif": "#167054", "Neutre": "#52649a",
            "Aspect non identifié": "#64717e"}
ETATS = dict(zip(config.ASPECT_STATES, ["Aspect non identifié", "Négatif", "Neutre", "Positif"]))
COLONNES = ["experience_id", "published_date", "organization", "region", "channel",
            "sentiment", "first_response_date", "response_delay_days", *config.ASPECTS]


def nombre(x, decimales=0):
    if pd.isna(x):
        return "Non disponible"
    return f"{x:,.{decimales}f}".replace(",", " ").replace(".", ",")


def pourcent(x):
    return "Non disponible" if pd.isna(x) else nombre(100 * x, 2) + " %"


@st.cache_data(show_spinner=False, max_entries=32)
def _lire(path, modification):
    # La date fait partie de la clé : remplacer le fichier invalide sa lecture.
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix == ".csv":
        return pd.read_csv(path)
    avis = pd.read_parquet(path, columns=COLONNES).drop_duplicates("experience_id")
    for col in ["organization", "region"]:
        avis[col] = avis[col].astype("string").fillna("Non renseigné")
    return avis, channel_table(avis)


def lire(path):
    return _lire(path, path.stat().st_mtime_ns)


def afficher_table(table):
    st.dataframe(table, hide_index=True)
