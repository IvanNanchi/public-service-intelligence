import pandas as pd
import plotly.express as px
import streamlit as st

from commun import BLEU, COULEURS, afficher_table, lire, nombre, pourcent
from psi import config, kpi

st.title("Tableau de bord")
st.caption("Qualité des services publics · Expériences publiées et annotations historiques")
try:
    avis, liens = lire(config.CLEAN)
except (OSError, ValueError, KeyError) as erreur:
    st.warning(f"Données attendues dans {config.CLEAN} · {erreur}")
    st.stop()

dates = avis.published_date.dropna()
if dates.empty:
    st.info("Aucune publication datée.")
    st.stop()
debut, fin = dates.min().date(), dates.max().date()
cles = ["periode", "organismes", "regions", "canaux"]


def reinitialiser():
    for cle in cles:
        st.session_state.pop(cle, None)


with st.expander("Filtres de la sélection", expanded=True):
    colonnes = st.columns(2)
    periode = colonnes[0].date_input("Publication du / au", (debut, fin), key="periode",
                                     format="DD/MM/YYYY")
    organismes = colonnes[1].multiselect("Organisme", sorted(avis.organization.unique()), key="organismes",
                                         placeholder="Tous les organismes")
    regions = colonnes[0].multiselect("Région de l’usager", sorted(avis.region.unique()), key="regions",
                                      placeholder="Toutes les régions")
    canaux = colonnes[1].multiselect("Canal", sorted(liens.channel.unique()), key="canaux",
                                     placeholder="Tous les canaux")
    st.button("Réinitialiser les filtres", on_click=reinitialiser)

if len(periode) != 2:
    st.info("Choisissez les deux bornes de la période.")
    st.stop()
source = kpi.apply_filters(avis, start=periode[0], end=periode[1])
selection = kpi.apply_filters(source, organization=organismes, region=regions, channel=canaux, liens=liens)
s = kpi.summary(selection)
n = nombre(s["n"])
st.caption(f"Du {periode[0]:%d/%m/%Y} au {periode[1]:%d/%m/%Y} inclus · {n} expériences sélectionnées")
cartes = st.columns(4)
for carte, titre, valeur, detail in zip(cartes,
        ["Expériences", "Ressentis négatifs", "Première réponse datée", "Délai médian"],
        [n, pourcent(s["negative_share"]), pourcent(s["answered_share"]),
         nombre(s["median_delay"], 1) + " j" if s["n_delays"] else "Non disponible"],
        ["Expériences distinctes", f"{nombre(s['negative'])} / {n} avis",
         f"{nombre(s['answered'])} / {n} avis", f"{nombre(s['n_delays'])} délais calendaires valides"]):
    carte.metric(titre, valeur)
    carte.caption(detail)
if selection.empty:
    st.info("Aucune expérience dans cette sélection. Période insuffisante.")
    st.stop()

st.subheader("Ressentis publiés")
distribution = selection.sentiment.value_counts().reindex(config.SENTIMENTS, fill_value=0)
table = distribution.rename_axis("Ressenti").reset_index(name="Expériences")
table["Part"] = (table["Expériences"] / s["n"]).map(pourcent)
st.plotly_chart(px.bar(table, x="Ressenti", y="Expériences", color="Ressenti", text="Part",
                       color_discrete_map=COULEURS))

st.subheader("Évolution mensuelle")
mensuel = kpi.monthly(selection).query("indicateur == 'Négatif'").set_index("mois")
# Les mois sans observation restent vides dans les courbes.
mois = pd.period_range(source.published_date.min(), source.published_date.max(), freq="M")
mensuel = mensuel.reindex(mois)
mensuel["Mois"] = [str(m) + (" (partiel)" if m.start_time.date() < max(debut, periode[0])
                             or m.end_time.date() > min(fin, periode[1]) else "") for m in mois]
mensuel["Part négative (%)"] = mensuel.proportion * 100
mensuel = mensuel.rename(columns={"volume": "Expériences"})
for col, mesure in zip(st.columns(2), ["Expériences", "Part négative (%)"]):
    col.plotly_chart(px.line(mensuel, x="Mois", y=mesure, markers=True))

st.subheader("Aspects annotés")
aspects = kpi.aspect_table(selection).rename(columns={"aspect": "Aspect", "negative": "Mentions négatives",
                                                     "annotated": "Annotés"})
aspects["Part négative (%)"] = aspects.negative_share * 100
aspects["Couverture"] = aspects.annotation_rate.map(pourcent)
aspects["Sans annotation"] = s["n"] - aspects["Annotés"]
aspects["Moins de 30 annotations"] = aspects["Annotés"] < 30
for col, mesure in zip(st.columns(2), ["Mentions négatives", "Part négative (%)"]):
    col.plotly_chart(px.bar(aspects, y="Aspect", x=mesure, orientation="h",
                            color_discrete_sequence=[BLEU]))
afficher_table(aspects[["Aspect", "Annotés", "Sans annotation", "Couverture", "Mentions négatives",
                        "Part négative (%)", "Moins de 30 annotations"]])
st.caption("Sous 30 annotations, les proportions sont à interpréter avec prudence.")

st.subheader("Organismes et canaux")
st.caption("Un avis multicanal compte une fois dans chacun de ses canaux.")
for onglet, dimension, libelle in zip(st.tabs(["Organismes", "Canaux"]), ["organization", "channel"],
                                      ["Organisme", "Canal"]):
    with onglet:
        groupes = kpi.group_table(selection, dimension).reset_index().rename(columns={
            dimension: libelle, "n": "Expériences", "negative": "Négatifs"})
        groupes["Part négative"] = groupes.negative_share.map(pourcent)
        st.plotly_chart(px.bar(groupes.head(10), y=libelle, x="Expériences", orientation="h",
                               hover_data=["Négatifs", "Part négative"]))
        afficher_table(groupes[[libelle, "Expériences", "Négatifs", "Part négative"]])

st.subheader("Que faut-il examiner ?")
notes = aspects[aspects["Annotés"] > 0]
if not notes.empty:
    for mesure in ["Mentions négatives", "Part négative (%)"]:
        ligne = notes.loc[notes[mesure].idxmax()]
        st.write(f"{mesure} en tête · **{ligne['Aspect']}** · {nombre(ligne['Mentions négatives'])} "
                 f"mentions négatives sur {nombre(ligne['Annotés'])} annotations ({pourcent(ligne.negative_share)}).")
else:
    st.info("Aucune annotation pour établir une priorité.")
comparaison = kpi.recent_change(selection, couverture=dates, bornes=periode)
if comparaison is None:
    st.info("Période insuffisante")
else:
    comparaison["Période"] = comparaison.debut + " → " + comparaison.fin
    comparaison["Écart (points)"] = comparaison.groupby("indicateur").proportion.diff() * 100
    comparaison["Part"] = comparaison.proportion.map(pourcent)
    afficher_table(comparaison.rename(columns={"indicateur": "Indicateur", "numerateur": "Effectif",
                   "denominateur": "Base"})[["Période", "Indicateur", "Effectif", "Base", "Part", "Écart (points)"]])
st.caption("La région est celle de l’usager. La première réponse datée ne mesure pas la résolution.")
