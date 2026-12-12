"""Page Importer les données."""
import hashlib

import streamlit as st
from pandas.api.types import is_numeric_dtype

from utils.data_processing import column_types, load_dataset, make_target
from utils.state import keep, reset_preprocessing, set_dataset
from utils.ui import PINK, TEXT, VIOLET, YELLOW, kpis, next_button, note, title

SEPARATORS = {"Détection automatique": None, "Virgule (,)": ",",
              "Point-virgule (;)": ";", "Tabulation": "\t"}


def show():
    title("Importer les données",
          "Chargez un fichier, vérifiez son aperçu et choisissez la variable à prédire.")
    separator = st.selectbox("Séparateur (fichiers CSV)", list(SEPARATORS))
    uploaded = st.file_uploader("Glissez-déposez votre dataset (CSV, Excel ou ARFF)",
                                type=["csv", "xlsx", "xlsm", "arff"])
    if uploaded is not None:
        content = uploaded.getvalue()
        file_id = (uploaded.name, hashlib.md5(content).hexdigest(), separator)
        info = st.session_state["file_info"]
        if info is None or info["id"] != file_id:
            try:
                df = load_dataset(content, uploaded.name, SEPARATORS[separator])
            except Exception as error:  # fichier illisible : message clair, sans traceback
                st.error(f"⚠️ Lecture impossible : {error}")
                return
            set_dataset(df, {"id": file_id, "name": uploaded.name,
                             "type": uploaded.name.rsplit(".", 1)[-1].upper()})

    df = st.session_state["df"]
    if df is None:
        note("Aucun dataset chargé pour le moment.", "yellow")
        return

    info = st.session_state["file_info"]
    st.success(f"✓ Statut : dataset « {info['name']} » chargé et partagé avec toutes les pages.")
    kpis([("Nom du fichier", info["name"], "Dataset actif", VIOLET), ("Type", info["type"], "Format", PINK),
          ("Lignes", len(df), "Observations", YELLOW), ("Colonnes", df.shape[1], "Variables", TEXT)])
    with st.container(key="card_preview"):
        st.subheader("Aperçu du dataset")
        st.dataframe(df.head(10), hide_index=True)

    with st.container(key="card_target"):
        st.subheader("🎯 Variable cible (classe à prédire)")
        columns = list(df.columns)
        current = st.session_state["target"]
        target = st.selectbox("Colonne cible", columns,
                              index=None, placeholder="Choisissez une colonne",
                              key=keep("w_target", current))
        if target is None:
            st.warning("⚠️ Sélectionnez la variable cible.")
            return
        bins = None
        many = is_numeric_dtype(df[target]) and df[target].nunique() > 10
        if many:
            note("Cette cible est numérique et continue. La classification exige des classes : "
                 "elle sera découpée en groupes de tailles proches (quantiles).", "yellow")
            saved = st.session_state["target_bins"] if target == current else None
            bins = st.radio("Nombre de classes", [2, 3, 4], horizontal=True,
                            key=keep(f"w_bins_{target}", saved or 3))
        try:
            classes = make_target(df[target].dropna(), bins)
        except (ValueError, TypeError) as error:
            st.error(f"⚠️ {error}")
            return
        n_classes = classes.nunique()
        categorical = target in column_types(df[[target]])[1]
        if n_classes < 2 or (n_classes > 20 and not categorical):
            st.error("⚠️ La cible doit avoir entre 2 et 20 classes. Choisissez une autre colonne.")
            return
        if n_classes > 20:
            st.warning("La cible a plus de 20 modalités. Utilisez Standardisation pour regrouper les variantes "
                       "équivalentes avant la classification, qui accepte au maximum 20 classes.")
        if (target, bins) != (current, st.session_state["target_bins"]):
            st.session_state.update(target=target, target_bins=bins, prep_choices=None)
            reset_preprocessing()
        st.dataframe(classes.value_counts().rename_axis("Classe").reset_index(name="Effectif"),
                     hide_index=True)
    next_button("Valider et explorer →", "Explorer les données")
