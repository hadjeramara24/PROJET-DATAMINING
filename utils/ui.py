"""Identité visuelle : CSS global, composants HTML et thème Plotly."""
from html import escape

import streamlit as st

VIOLET, PINK, YELLOW = "#C9ABFF", "#F3ACD0", "#F5CB90"
TEXT, MUTED = "#F7EFFB", "#C0AEC9"
PANEL, RAISED, GRID = "#21192D", "#30233E", "#463653"
PALETTE = [VIOLET, PINK, "#9BA8F5", YELLOW, "#DD83B6"]
MODEL_COLORS = {"KNN": VIOLET, "Naïve Bayes": PINK, "C4.5": PALETTE[2], "CART": YELLOW}

PAGES = {
    "Accueil": "🏠", "Importer les données": "📂", "Explorer les données": "🔎",
    "Prétraitement": "⚙️", "Classification": "🤖", "Comparaison": "📊",
    "Évaluation": "📈", "Prédiction": "🎯",
}

def html(content):
    st.markdown(content, unsafe_allow_html=True)


def title(text, subtitle):
    html(f'<div class="page-title"><h1>{escape(text)}</h1><p>{escape(subtitle)}</p></div>')


def kpis(items):
    """items : liste de (libellé, valeur, note, couleur)."""
    for column, (label, value, note, color) in zip(st.columns(len(items)), items):
        with column:
            html(f'<div class="kpi"><div class="label">{escape(str(label))}</div>'
                 f'<div class="value" style="color:{color}">{escape(str(value))}</div>'
                 f'<div class="note">{escape(str(note))}</div></div>')


def note(text, color="violet"):
    html(f'<div class="note-box note-{color}">{escape(text)}</div>')


def hero(label, value, detail, color=VIOLET):
    html(f'<div class="hero-result" style="background-color:{color}"><div>{escape(label)}</div>'
         f'<div class="big">{escape(str(value))}</div><div>{escape(detail)}</div></div>')


def stepper(steps, current, done=()):
    parts = []
    for step in steps:
        css = "on" if step == current else "done" if step in done else ""
        mark = "● " if step == current else "✓ " if step in done else ""
        parts.append(f'<span class="{css}">{mark}{escape(step)}</span>')
    html('<div class="steps">' + "<i>→</i>".join(parts) + "</div>")


def dataset_chip():
    df, info = st.session_state["df"], st.session_state["file_info"]
    html(f'<div class="chip"><small>Dataset actuel</small><b>{escape(info["name"])}</b>'
         f'<small>{len(df)} lignes • {df.shape[1]} colonnes</small></div>')


def goto(page):
    """À utiliser comme callback on_click : change la page avant le rafraîchissement."""
    st.session_state["nav"] = page


def next_button(label, page):
    st.button(label, key=f"go_{page}", on_click=goto, args=(page,), type="primary")


def require_data():
    if st.session_state["df"] is None:
        st.warning("⚠️ Veuillez d'abord importer un dataset.")
        next_button("📂 Importer un dataset", "Importer les données")
        return False
    return True


def require_target():
    if st.session_state["target"] is None:
        st.warning("⚠️ Sélectionnez la variable cible.")
        next_button("Choisir la variable cible", "Importer les données")
        return False
    return True


def require_models():
    if not st.session_state["results"]:
        st.warning("⚠️ Veuillez d'abord lancer une classification.")
        next_button("🤖 Aller à la classification", "Classification")
        return False
    return True


def percent(value):
    return f"{100 * value:.1f} %"


def plot(figure, height=380, key=None):
    figure.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                         plot_bgcolor=PANEL, font={"family": "DM Sans, system-ui, sans-serif", "color": TEXT},
                         hoverlabel={"bgcolor": RAISED, "bordercolor": GRID, "font_color": TEXT},
                         margin={"l": 10, "r": 10, "t": 40, "b": 10}, colorway=PALETTE)
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    st.plotly_chart(figure, theme=None, key=key)
