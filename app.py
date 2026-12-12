"""Point d'entrée : streamlit run app.py"""
import logging

import streamlit as st

st.set_page_config(page_title="ML Data Mining Classifier", page_icon="🤖", layout="wide",
                   initial_sidebar_state="expanded")

from pages import (accueil, classification, comparaison, evaluation, explorer,  # noqa: E402
                   importer, prediction, preprocessing)
from utils.state import init_state  # noqa: E402
from utils.ui import PAGES, html, inject_css  # noqa: E402

ROUTES = {
    "Accueil": accueil, "Importer les données": importer, "Explorer les données": explorer,
    "Prétraitement": preprocessing, "Classification": classification,
    "Comparaison": comparaison, "Évaluation": evaluation, "Prédiction": prediction,
}

init_state()
inject_css()

with st.sidebar:
    html('<div style="font:700 1.15rem \'Space Grotesk\',sans-serif;margin:0 0 20px">'
         '🌳 ML Data Mining<br><span style="color:#BBA7F5">Classifier</span></div>')
    page = st.radio("Navigation", list(PAGES), key="nav", label_visibility="collapsed",
                    format_func=lambda name: f"{PAGES[name]} {name}")
    if st.session_state["df"] is not None:
        from html import escape
        df, info = st.session_state["df"], st.session_state["file_info"]
        html(f'<div class="chip" style="margin-top:24px"><small>Dataset actif</small>'
             f'<b>{escape(info["name"])}</b><small>{len(df)} lignes · {df.shape[1]} colonnes</small></div>')

try:
    ROUTES[page].show()
except ValueError as error:
    st.error(f"⚠️ Opération impossible : {error}")
except Exception:  # le détail va dans le terminal, jamais à l'écran
    logging.exception("Erreur sur la page %s", page)
    st.error("⚠️ Une erreur inattendue est survenue. Vérifiez les données et les paramètres, "
             "ou consultez le terminal.")
