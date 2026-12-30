import pandas as pd
import plotly.express as px
import streamlit as st

from commun import COULEURS, ETATS, afficher_table, lire, nombre, pourcent
from psi import config
from psi.explain import expliquer
from psi.inference import InputError, predict_experience
from psi.model_io import ModelUnavailable

st.title("Analyse NLP")
st.caption("Prédire le ressenti d’un témoignage · Saisie individuelle locale")
exemples = {
    "Positif": ("Accueil chaleureux", "Merci pour votre accueil chaleureux et votre réponse rapide."),
    "Négatif": ("Document manquant", "Je n’ai toujours pas reçu mon document malgré plusieurs relances."),
    "Mixte": ("Difficulté à obtenir une réponse",
              "La conseillère a été très aimable, mais après trois semaines je n’ai toujours pas de réponse."),
}


def remplir(nom):
    st.session_state["titre"], st.session_state["description"] = exemples[nom]


st.caption("Essayer un exemple fictif")
for col, nom in zip(st.columns(3), exemples):
    col.button(nom, on_click=remplir, args=(nom,))
with st.form("analyse"):
    titre = st.text_input("Titre de l’expérience (facultatif)", key="titre")
    description = st.text_area("Description de l’expérience", height=160, key="description")
    soumis = st.form_submit_button("Analyser l’expérience", type="primary")
if not soumis:
    st.stop()
try:
    with st.spinner("Analyse en cours…"):
        resultat = predict_experience(titre, description)
except (InputError, ModelUnavailable) as erreur:
    st.warning(str(erreur))
    st.stop()

st.subheader("Ressenti global prédit")
st.metric("Ressenti", resultat["global_sentiment"])
scores = resultat["scores"]
if scores["global"] is not None:
    st.caption("Probabilité estimée pour cet avis · " + pourcent(scores["global"]))
st.subheader("Prédictions par aspect")
table = []
for cle, nom in zip(config.ASPECTS, config.ASPECT_NAMES):
    ligne = {"Aspect": nom, "Prédiction": ETATS[resultat["aspects"][cle]]}
    if scores["aspects"] is not None:
        ligne["Probabilité estimée"] = pourcent(scores["aspects"][cle])
    table.append(ligne)
afficher_table(pd.DataFrame(table))
st.caption("Un aspect non identifié peut tout de même être évoqué dans le récit.")
version = resultat["model_version"]
st.caption(f"Version {version} · Global : {resultat['models']['global']} · Aspects : {resultat['models']['aspects']}")
for message in resultat["warnings"]:
    st.info(message)
st.write("Le ressenti neutre reste difficile à reconnaître.")
try:
    manifeste = lire(config.MANIFEST)
    if manifeste["version"] == version:
        modele = manifeste["composants"]["global"]["modele"]
        _, rep = config.run_paths(manifeste["mode"], version)
        classes = lire(rep / "test" / f"{modele}_classes.csv")
        neutres = classes[(classes.classe == "Neutre") & (classes.run_id == version)
                         & (classes.partition == "test") & (classes.modele == modele)]
        if len(neutres) == 1:
            classe = neutres.iloc[0]
            st.caption(f"Sur le corpus de test · Rappel neutre {pourcent(classe.recall)} · "
                       f"Précision neutre {pourcent(classe.precision)} · {nombre(classe.support)} vrais neutres.")
except (OSError, ValueError, KeyError, AttributeError):
    st.caption("Mesures de test indisponibles pour cette version.")

st.subheader("Pourquoi ce ressenti global ?")
try:
    explication = expliquer(titre, description)
except (ModelUnavailable, ValueError) as erreur:
    st.info(f"Explication indisponible · {erreur}")
    st.stop()
if not explication["disponible"]:
    st.info(explication["raison"])
    st.stop()
termes = pd.DataFrame(explication["termes"])
if not termes.empty:
    termes = termes.sort_values("contribution")
    termes["Effet"] = termes.contribution.map(lambda x: "Favorable" if x >= 0 else "Défavorable")
    st.plotly_chart(px.bar(termes, x="contribution", y="terme", color="Effet", orientation="h",
                    labels={"contribution": "Contribution au score linéaire", "terme": "Terme"},
                    color_discrete_map={"Favorable": COULEURS["Positif"], "Défavorable": COULEURS["Négatif"]}))
else:
    st.info("Aucun terme reconnu dans le vocabulaire du modèle.")
st.caption(f"{resultat['models']['global']} · Classe {explication['classe']} · Principaux termes actifs. "
           f"Tous les termes et le biais ({nombre(explication['biais'], 4)}) donnent le score "
           f"linéaire {nombre(explication['score_lineaire'], 4)}.")
