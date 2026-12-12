"""Page Explorer les données."""
import plotly.express as px
import streamlit as st

from utils.charts import correlation_chart
from utils.data_processing import column_types, iqr_bounds, make_target, outlier_mask
from utils.ui import (PINK, TEXT, VIOLET, YELLOW, kpis, next_button, note, plot, require_data,
                      title)


def show():
    title("Explorer les données", "Statistiques, distributions et valeurs aberrantes du dataset brut.")
    if not require_data():
        return
    df = st.session_state["df"]
    numeric, categorical = column_types(df)
    table, stats, graphs, outliers = st.tabs(["Tableau", "Statistiques", "Graphiques", "Outliers"])

    with table:
        st.dataframe(df.head(5), height=260)
        st.caption("Aperçu limité aux 5 premières lignes du dataset.")

    with stats:
        kpis([("Lignes", len(df), "", VIOLET), ("Colonnes", df.shape[1], "", TEXT),
              ("Variables numériques", len(numeric), "", YELLOW),
              ("Variables catégorielles", len(categorical), "", PINK),
              ("Valeurs manquantes", int(df.isna().sum().sum()), "Cellules vides", PINK)])
        if numeric:
            st.subheader("Variables numériques")
            summary = df[numeric].agg(["mean", "median", "min", "max", "std"]).T
            summary.columns = ["Moyenne", "Médiane", "Minimum", "Maximum", "Écart-type"]
            st.dataframe(summary.round(3))
        st.subheader("Types et valeurs manquantes")
        overview = df.dtypes.astype(str).to_frame("Type")
        overview["Manquantes"] = df.isna().sum()
        overview["Valeurs distinctes"] = df.nunique()
        st.dataframe(overview)
        st.subheader("Lignes dupliquées")
        duplicated = df[df.duplicated(keep=False)]
        if duplicated.empty:
            note("Aucune ligne dupliquée détectée.", "green")
        else:
            st.warning(f"{len(duplicated)} lignes appartiennent à des groupes de doublons.")
            st.dataframe(duplicated)

    with graphs:
        left, right = st.columns(2)
        with left:
            if numeric:
                column = st.selectbox("Histogramme : variable numérique", numeric)
                plot(px.histogram(df, x=column, nbins=30), key="hist")
            else:
                note("Aucune variable numérique.", "yellow")
        with right:
            column = st.selectbox("Diagrammes : variable", categorical + numeric)
            counts = df[column].fillna("Manquant").astype(str).value_counts()
            if len(counts) > 12:
                note("Seules les 12 valeurs les plus fréquentes sont affichées.", "yellow")
            top = counts.head(12).rename_axis("Valeur").reset_index(name="Effectif")
            plot(px.bar(top, x="Valeur", y="Effectif"), key="bar")
            plot(px.pie(top, names="Valeur", values="Effectif", hole=0.6), key="donut")
        if len(numeric) >= 2:
            correlation_chart(df[numeric].corr(), "corr_explorer")
        else:
            note("Il faut au moins 2 variables numériques pour la matrice de corrélation.", "yellow")
        st.subheader("Distribution des classes")
        target = st.session_state["target"]
        if target is None:
            st.warning("⚠️ Sélectionnez la variable cible.")
        else:
            classes = make_target(df[target].dropna(), st.session_state["target_bins"])
            counts = classes.value_counts().rename_axis("Classe").reset_index(name="Effectif")
            figure = px.bar(counts, x="Classe", y="Effectif", color="Classe", text="Effectif")
            figure.update_xaxes(type="category")
            plot(figure, key="classes")

    with outliers:
        bounds = iqr_bounds(df)
        if not bounds:
            note("Aucune variable numérique adaptée à la méthode IQR.", "yellow")
        else:
            mask = outlier_mask(df, bounds)
            column = st.selectbox("Variable", list(bounds))
            kpis([("Outliers dans cette variable", int(mask[column].sum()), "Méthode IQR", PINK),
                  ("Outliers au total", int(mask.sum().sum()), "Valeurs", YELLOW),
                  ("Lignes concernées", int(mask.any(axis=1).sum()), f"sur {len(df)}", VIOLET)])
            plot(px.box(df, x=column, points="outliers"), key="box_explorer")
            st.dataframe(mask.sum().rename("Nombre d'outliers").to_frame())

    next_button("Passer au prétraitement →", "Prétraitement")
