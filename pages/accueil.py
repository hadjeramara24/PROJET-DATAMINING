"""Page Accueil."""
import streamlit as st

from utils.models import MODEL_NAMES
from utils.ui import (MODEL_COLORS, PINK, TEXT, VIOLET, YELLOW, kpis, next_button, note,
                      percent, stepper, title)

STEPS = ["Importer", "Explorer", "Prétraiter", "Classifier", "Évaluer", "Comparer", "Prédire"]


def show():
    title("ML Data Mining Classifier",
          "Importez, prétraitez, entraînez et évaluez vos modèles de Machine Learning.")
    df, results = st.session_state["df"], st.session_state["results"]
    best = max(results.values(), key=lambda r: r["metrics"]["Accuracy"], default=None)
    kpis([
        ("Datasets", f"{len(df)} lignes" if df is not None else "—",
         st.session_state["file_info"]["name"] if df is not None else "Aucun dataset chargé", VIOLET),
        ("Variables", df.shape[1] if df is not None else "—", "Colonnes du dataset", PINK),
        ("Modèles", len(MODEL_NAMES), f"{len(results)} entraîné(s)", TEXT),
        ("Meilleure accuracy", percent(best["metrics"]["Accuracy"]) if best else "—",
         best["name"] if best else "Après entraînement", YELLOW),
    ])

    done = []
    if df is not None:
        done.append("Importer")
    if st.session_state["prep_config"]:
        done.append("Prétraiter")
    if results:
        done.append("Classifier")
    st.subheader("Votre pipeline")
    stepper(STEPS, None, done)
    next_button("Commencer →", "Importer les données")

    if results:
        with st.container(key="card_home"):
            st.subheader("Accuracy par modèle")
            for name, result in results.items():
                value = result["metrics"]["Accuracy"]
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between"><span>{name}</span>'
                    f'<span>{percent(value)}</span></div><div style="background:#2B2937;border-radius:9px;'
                    f'margin:6px 0 16px"><div style="width:{100 * value:.1f}%;height:10px;border-radius:9px;'
                    f'background:{MODEL_COLORS[name]}"></div></div>', unsafe_allow_html=True)
    else:
        note("4 algorithmes disponibles : KNN, Naïve Bayes, C4.5 et CART. "
             "Importez un dataset pour commencer.")
