"""Point d'entrée : streamlit run app.py"""
import logging
from base64 import b64encode
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="ML Data Mining Classifier", page_icon="🤖", layout="wide",
                   initial_sidebar_state="expanded")

from pages import (accueil, classification, comparaison, evaluation, explorer,  # noqa: E402
                   importer, prediction, preprocessing)
from utils.state import init_state  # noqa: E402
from utils.ui import PAGES, goto, html  # noqa: E402

ROUTES = {
    "Accueil": accueil, "Importer les données": importer, "Explorer les données": explorer,
    "Prétraitement": preprocessing, "Classification": classification,
    "Comparaison": comparaison, "Évaluation": evaluation, "Prédiction": prediction,
}
ASSETS = Path(__file__).resolve().parent / "assets"


def inject_theme(show_artwork):
    css = (ASSETS / "theme.css").read_text(encoding="utf-8")
    if show_artwork:
        image = b64encode((ASSETS / "data-layers.jpg").read_bytes()).decode("ascii")
        css += f"\n:root {{ --header-art: url(data:image/jpeg;base64,{image}); }}"
    html(f"<style>{css}</style>")


def go_back():
    history = st.session_state["nav_history"]
    if len(history) > 1:
        history.pop()
        goto(history[-1])


init_state()
show_artwork = st.session_state.get("nav", "Accueil") == "Accueil"
inject_theme(show_artwork)

with st.sidebar:
    brand_class = "app-brand app-brand-home" if show_artwork else "app-brand"
    html(f'<div class="{brand_class}"><span class="brand-mark" aria-hidden="true"></span>'
         '<div><strong>ML Data Mining</strong><small>Classifier</small></div></div>')
    page = st.radio("Navigation", list(PAGES), key="nav", label_visibility="collapsed",
                    format_func=lambda name: f"{PAGES[name]} {name}")
    if st.session_state["df"] is not None:
        from html import escape
        df, info = st.session_state["df"], st.session_state["file_info"]
        html(f'<div class="chip" style="margin-top:24px"><small>Dataset actif</small>'
             f'<b>{escape(info["name"])}</b><small>{len(df)} lignes · {df.shape[1]} colonnes</small></div>')

history = st.session_state.setdefault("nav_history", [])
if not history or history[-1] != page:
    history.append(page)
st.button("← Retour", key="nav_back", on_click=go_back, disabled=len(history) < 2)

try:
    ROUTES[page].show()
except ValueError as error:
    st.error(f"⚠️ Opération impossible : {error}")
except Exception:  # le détail va dans le terminal, jamais à l'écran
    logging.exception("Erreur sur la page %s", page)
    st.error("⚠️ Une erreur inattendue est survenue. Vérifiez les données et les paramètres, "
             "ou consultez le terminal.")
