import pandas as pd
import plotly.express as px
import streamlit as st

from commun import afficher_table, lire, nombre
from psi import config

st.title("Comparaison des modèles")
st.caption("Performances de classification · Rapports enregistrés")
try:
    manifeste = lire(config.MANIFEST)
except (OSError, ValueError):
    manifeste = {}
    st.warning(f"Sélection active indisponible · {config.MANIFEST}")

# Chaque dossier représente une évaluation indépendante. Les anciens rapports
# d’apprentissage restent consultables un par un, sur leur validation uniquement.
sources = {}
for path in config.REPORTS.glob("*/*/*/*"):
    mode, run, dossier, fichier = path.relative_to(config.REPORTS).parts
    if dossier in ["validation", "test"] and fichier in ["metrics.csv", "aspect_metrics.csv"]:
        sources[(mode, dossier, run)] = path.parent
    elif fichier == "resultats.json":
        sources[(mode, "validation", run)] = path
if not sources:
    st.info(f"Rapports attendus dans {config.REPORTS}/mode/run/partition ou famille.")
    st.stop()
colonnes = st.columns(3)
modes = sorted({m for m, _, _ in sources}, key=lambda m: (m != "quick", m))
mode = colonnes[0].selectbox("Mode", modes)
partitions = sorted({p for m, p, _ in sources if m == mode}, reverse=True)
partition = colonnes[1].selectbox("Partition", partitions)
runs = sorted([r for m, p, r in sources if (m, p) == (mode, partition)],
              key=lambda r: (r != manifeste.get("version"), r))
run = colonnes[2].selectbox("Run", runs)
source = sources[mode, partition, run]
if mode == "smoke":
    st.info("Smoke · Contrôle technique sur un échantillon distinct.")
st.caption("Chaque vue concerne un seul run, un mode et une partition. Les scores de runs différents "
           "peuvent porter sur des échantillons différents.")


def rapport_csv(nom, colonnes=(), dossier=source):
    path = dossier / nom
    try:
        table = lire(path)
        # Écarter les lignes étrangères au run affiché.
        for cle, valeur in [("mode", mode), ("partition", partition), ("run_id", run)]:
            if cle in table:
                table = table[table[cle] == valeur]
        if not set(colonnes).issubset(table.columns):
            raise ValueError("Colonnes attendues absentes")
        return table
    except (OSError, ValueError) as erreur:
        st.info(f"Non disponible · {path.name} · {erreur}")
        return pd.DataFrame()


def montrer_globaux(mesures, classes, matrices):
    if mesures.empty:
        st.info("Aucune mesure globale disponible pour cette partition.")
        return
    for col, cle, label in zip(st.columns(2), ["f1_macro", "accuracy"], ["F1 macro", "Accuracy"]):
        figure = px.bar(mesures, x="modele", y=cle, range_y=[0, 1], text_auto=".3f",
                        labels={"modele": "Modèle", cle: label})
        col.plotly_chart(figure)
    details = mesures.rename(columns={"modele": "Modèle", "source_run": "Run source", "latence_ms": "Latence (ms)",
                                      "secondes_famille": "Entraînement famille (s)", "octets": "Artefact (octets)",
                                      "materiel": "Matériel", "origine": "Origine"})
    afficher_table(details.drop(columns=["mode", "partition", "tache", "run_id"], errors="ignore"))
    if not classes.empty:
        st.subheader("Reconnaissance des neutres")
        afficher_table(classes.loc[classes.classe == "Neutre", ["modele", "precision", "recall", "f1-score", "support"]]
                       .rename(columns={"modele": "Modèle", "precision": "Précision", "recall": "Rappel",
                                        "f1-score": "F1", "support": "Effectif"}))
    nom = st.selectbox("Modèle", mesures.modele.unique())
    if not classes.empty:
        afficher_table(classes.loc[classes.modele == nom, ["classe", "precision", "recall", "f1-score", "support"]]
                       .rename(columns={"classe": "Classe", "precision": "Précision", "recall": "Rappel",
                                        "f1-score": "F1", "support": "Effectif"}))
    matrice = matrices(nom)
    if not matrice.empty:
        unite = st.radio("Matrice de confusion", ["Effectifs", "Pourcentage par ligne"], horizontal=True)
        if unite != "Effectifs":
            matrice = matrice.div(matrice.sum(axis=1).replace(0, float("nan")), axis=0) * 100
        st.plotly_chart(px.imshow(matrice, text_auto=".1f" if unite != "Effectifs" else True,
                        color_continuous_scale="Blues", labels={"x": "Classe prédite", "y": "Vérité terrain",
                                                                "color": unite}))


def montrer_aspects(dossier):
    table = rapport_csv("aspect_metrics.csv", ["aspect", "vue", "effectif", "accuracy", "f1_macro",
                                               "modele", "omissions", "rappel"], dossier=dossier)
    if not table.empty:
        if table.modele.nunique() > 1:
            famille = st.selectbox("Modèle des aspects", table.modele.unique())
            table = table[table.modele == famille]
        polarite = table[table.vue == "polarite"]
        if set(polarite.aspect) == set(config.ASPECTS) and polarite.f1_macro.notna().all():
            st.metric("F1 macro moyen de polarité", nombre(polarite.f1_macro.mean(), 4))
        table["Aspect"] = table.aspect.map(dict(zip(config.ASPECTS, config.ASPECT_NAMES)))
        for vue, titre, indicateurs in [
                ("etats", "Classification sur quatre états", ["accuracy", "f1_macro"]),
                ("detection", "Détection des annotations", ["omissions", "rappel"]),
                ("polarite", "Polarité sur les avis annotés", ["f1_macro"])]:
            st.subheader(titre)
            lignes = table[table.vue == vue]
            afficher_table(lignes[["Aspect", "effectif", *indicateurs]].rename(columns={
                "effectif": "Effectif", "omissions": "Annotations manquées", "rappel": "Rappel",
                "accuracy": "Accuracy", "f1_macro": "F1 macro"}))
        st.caption("Un avis annoté prédit « non identifié » compte comme une erreur de polarité.")


if source.is_file():
    try:
        archive = lire(source)
        st.caption(f"Famille {archive['famille']} · Entraînement {nombre(archive['train'])} · "
                   f"Validation {nombre(archive['validation'])} · {archive.get('materiel', '')}")
        st.caption("Empreinte de validation · " + archive["empreinte_validation"])
        modeles = archive["modeles"] if "modeles" in archive else {archive["famille"]: archive["mesures"]}
        mesures, classes = [], []
        for nom, stats in modeles.items():
            mesures.append({"modele": nom, "accuracy": stats["accuracy"], "f1_macro": stats["f1_macro"]})
            for classe in config.SENTIMENTS:
                classes.append({"modele": nom, "classe": classe, **stats["par_classe"][classe]})
        st.caption(f"Run complet · {nombre(archive.get('secondes'), 2)} s · {nombre(archive.get('octets'))} octets")
        def matrice_archive(nom):
            return pd.DataFrame(modeles[nom]["confusion"], index=archive["classes"], columns=archive["classes"])
        montrer_globaux(pd.DataFrame(mesures), pd.DataFrame(classes), matrice_archive)
        rapports_aspects = sorted(source.parents[1].glob("e08/*/aspect_metrics.csv"))
        if rapports_aspects:
            dossier = st.selectbox("Rapport des aspects E08", [p.parent for p in rapports_aspects],
                                   format_func=lambda p: p.name)
            montrer_aspects(dossier)
    except (ValueError, KeyError, OSError, TypeError) as erreur:
        st.info(f"Rapport partiel · {source.name} · {erreur}")
    st.stop()

# Le manifeste historique décrit la population de cette évaluation précise.
try:
    art, _ = config.run_paths(mode, run)
    selection = lire(art / "manifest.json")
    echantillon = selection["echantillons"][partition]
    st.caption(f"Entraînement · {nombre(selection['echantillons']['train']['n'])} avis · "
               f"{partition.capitalize()} · {nombre(echantillon['n'])} avis")
    st.caption("Empreinte de la partition · " + echantillon["signature"])
    if run == manifeste.get("version"):
        compos = manifeste["composants"]
        st.info(f"Sélection E09 · Global : {compos['global']['modele']} · Aspects : {compos['aspects']['modele']}. "
                "La décision privilégie le F1 macro de validation, puis les erreurs sur les neutres.")
except (ValueError, OSError, KeyError):
    st.info("Manifeste historique indisponible. Comparabilité des empreintes non vérifiable.")
if partition == "test":
    st.caption("Généralisation · Seuls les composants du test final enregistré sont disponibles.")

global_, aspects = st.tabs(["Ressenti global", "Aspects"])
with global_:
    mesures = rapport_csv("metrics.csv", ["modele", "accuracy", "f1_macro"])
    tables = []
    for nom in mesures.get("modele", []):
        table = rapport_csv(f"{nom}_classes.csv", ["classe", "modele", "precision", "recall", "f1-score", "support"])
        if not table.empty:
            tables.append(table)

    def matrice_csv(nom):
        table = rapport_csv(f"{nom}_confusion.csv", ["observe", *config.SENTIMENTS])
        return table if table.empty else table.set_index("observe")[config.SENTIMENTS]

    montrer_globaux(mesures, pd.concat(tables) if tables else pd.DataFrame(), matrice_csv)
with aspects:
    montrer_aspects(source)
