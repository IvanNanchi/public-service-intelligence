import streamlit as st
st.set_page_config(page_title="Public Service Intelligence", layout="wide")
st.sidebar.header("Public Service Intelligence")
st.sidebar.caption("Projet indépendant · Expériences publiées, représentativité limitée. "
                   "[DITP / Services Publics+](https://www.data.gouv.fr/datasets/liste-des-experiences-partagees-par-les-usagers), "
                   "Licence Ouverte 2.0. Export de référence : 22/03/2019–24/12/2026.")
# Un seul mode de navigation : st.navigation + st.Page
pages = [
    st.Page("views/dashboard.py", title="Tableau de bord", default=True),
    st.Page("views/analyse.py", title="Analyse NLP"),
    st.Page("views/comparaison.py", title="Comparaison des modèles"),
]
st.navigation(pages).run()
