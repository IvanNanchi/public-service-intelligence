import streamlit as st
st.set_page_config(page_title="Public Service Intelligence", layout="wide")
st.sidebar.header("Public Service Intelligence")
# Un seul mode de navigation : st.navigation + st.Page
pages = [
    st.Page("views/dashboard.py", title="Tableau de bord", default=True),
    st.Page("views/analyse.py", title="Analyse NLP"),
    st.Page("views/comparaison.py", title="Comparaison des modèles"),
]
st.navigation(pages).run()
