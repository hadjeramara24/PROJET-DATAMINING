"""Identité visuelle : CSS global, composants HTML et thème Plotly."""
from html import escape

import streamlit as st

VIOLET, PINK, YELLOW, TEXT, MUTED = "#BBA7F5", "#F5AFCB", "#F4DD8F", "#F4F1EA", "#A9A5B8"
PANEL, RAISED, GRID = "#1A1922", "#23212D", "#34313F"
PALETTE = [VIOLET, PINK, YELLOW, "#DCD8E8", "#8F86B5"]
MODEL_COLORS = {"KNN": "#DCD8E8", "Naïve Bayes": PINK, "C4.5": VIOLET, "CART": YELLOW}

PAGES = {
    "Accueil": "🏠", "Importer les données": "📂", "Explorer les données": "🔎",
    "Prétraitement": "⚙️", "Classification": "🤖", "Comparaison": "📊",
    "Évaluation": "📈", "Prédiction": "🎯",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp button { font-family: 'Inter', sans-serif; }
.stApp { background: radial-gradient(900px 500px at 80% 0%, #1C1829 0%, #0E0D13 70%); color: #F4F1EA; }
.stApp h1, .stApp h2, .stApp h3 { font-family: 'Space Grotesk', sans-serif; color: #F4F1EA; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stSidebarNav"] { display: none; }
.block-container { max-width: 1320px; padding-top: 3.2rem; padding-bottom: 3rem; }

/* Sidebar et navigation */
section[data-testid="stSidebar"] { background: #131219; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 6px; }
section[data-testid="stSidebar"] div[role="radiogroup"] label {
  width: 100%; padding: 11px 14px; border-radius: 14px; cursor: pointer; transition: all .2s; }
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: #23212D; }
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
  background: #BBA7F5; box-shadow: 0 0 24px rgba(187,167,245,.38); }
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p { color: #17131F; font-weight: 600; }
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:focus-visible) { outline: 2px solid #F4DD8F; }

/* Boutons */
.stButton button, .stDownloadButton button {
  border-radius: 999px; border: 0; background: #35323F; color: #F4F1EA; min-height: 44px; transition: all .2s; }
.stButton button:hover, .stDownloadButton button:hover { filter: brightness(1.15); color: #F4F1EA; }
:is(.stButton button[kind="primary"], [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-primaryFormSubmit"]) {
  background: linear-gradient(90deg, #BBA7F5, #F5AFCB); color: #17131F;
  box-shadow: 0 0 28px rgba(213,171,224,.3); }
:is(.stButton button[kind="primary"], [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-primaryFormSubmit"]) p { color: #17131F; font-weight: 700; }

/* Cartes : conteneurs dont la clé commence par "card" */
div[class*="st-key-card"] { background: #1A1922; border-radius: 22px; padding: 24px;
  box-shadow: 0 8px 24px rgba(0,0,0,.18); }
[data-testid="stFileUploaderDropzone"] { background: #1A1922; border: 2px dashed #6F60A8; border-radius: 22px; padding: 34px; }
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"] { background: #2B2937; border-radius: 12px; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border-radius: 14px; overflow: hidden; }
[data-testid="stGraphVizChart"] { overflow: auto; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { border-radius: 999px; padding: 8px 20px; background: #23212D; }
.stTabs [aria-selected="true"] { background: #322C4A; }

/* Composants maison */
.page-title h1 { margin: 0; font-size: 2.1rem; padding: 0; }
.page-title p { color: #A9A5B8; margin: 8px 0 14px; }
.kpi { background: #1A1922; border-radius: 20px; padding: 22px; margin-bottom: 10px; min-height: 135px; }
.kpi .label { color: #A9A5B8; font-size: .9rem; }
.kpi .value { font: 700 2.1rem 'Space Grotesk', sans-serif; margin: 6px 0; overflow-wrap: anywhere; }
.kpi .note { color: #A9A5B8; font-size: .8rem; }
.chip { background: #1A1922; border-radius: 18px; padding: 16px 20px; box-shadow: 0 0 24px rgba(244,221,143,.1); }
.chip small { color: #A9A5B8; } .chip b { display: block; color: #F4DD8F; margin: 4px 0; overflow-wrap: anywhere; }
.steps { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; background: #1A1922;
  border-radius: 18px; padding: 14px; margin: 6px 0 18px; }
.steps span { padding: 9px 14px; border-radius: 999px; color: #A9A5B8; }
.steps span.on { background: #BBA7F5; color: #17131F; font-weight: 600; box-shadow: 0 0 22px rgba(187,167,245,.4); }
.steps span.done { color: #F4F1EA; background: #23212D; }
.steps i { color: #6F60A8; font-style: normal; }
.note-box { border-radius: 14px; padding: 15px 18px; line-height: 1.6; margin: 8px 0; }
.note-violet { background: #2A2440; color: #E4DDFB; } .note-pink { background: #2E1F2A; color: #F5AFCB; }
.note-yellow { background: #3A3320; color: #F4DD8F; }
.hero-result { border-radius: 22px; padding: 26px; color: #17131F; margin: 10px 0;
  box-shadow: 0 0 30px rgba(187,167,245,.25); }
.hero-result .big { font: 700 2.3rem 'Space Grotesk', sans-serif; margin: 6px 0; overflow-wrap: anywhere; }
.code-sample { background: #121118; border-radius: 12px; padding: 14px; font-family: monospace; line-height: 1.9; min-height: 120px; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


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
    html(f'<div class="hero-result" style="background:{color}"><div>{escape(label)}</div>'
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
                         plot_bgcolor="rgba(0,0,0,0)", font={"family": "Inter", "color": TEXT},
                         margin={"l": 10, "r": 10, "t": 40, "b": 10}, colorway=PALETTE)
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    st.plotly_chart(figure, theme=None, key=key)
