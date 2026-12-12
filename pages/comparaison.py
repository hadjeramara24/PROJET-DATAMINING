"""Page Comparaison des 4 modèles."""
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.models import MODEL_NAMES, train_model
from utils.state import save_result
from utils.ui import hero, next_button, note, percent, plot, require_data, require_models, title


def show():
    title("Comparaison des modèles", "Même découpage 70 / 30 et même configuration pour tous.")
    if not require_data() or not require_models():
        return
    results = st.session_state["results"]
    missing = [n for n in MODEL_NAMES if n not in results]
    if missing:
        note("Pas encore entraîné(s) : " + ", ".join(missing), "yellow")
        if st.button("Entraîner les modèles manquants (paramètres par défaut)", type="primary"):
            last = st.session_state["last_model"]
            for name in missing:
                try:
                    save_result(train_model(name, st.session_state["df"], st.session_state["target"],
                                            st.session_state["target_bins"], st.session_state["prep_config"]))
                except ValueError as error:
                    st.error(f"⚠️ {name} : {error}")
            st.session_state["last_model"] = last
            results = st.session_state["results"]

    table = pd.DataFrame([{"Modèle": n, **results[n]["metrics"]} for n in MODEL_NAMES if n in results])
    best_score = table["Accuracy"].max()
    winners = table.loc[(table["Accuracy"] - best_score).abs() < 1e-12, "Modèle"].tolist()
    hero("🏆 Meilleur modèle" if len(winners) == 1 else "🏆 Meilleurs modèles (ex æquo)",
         " · ".join(winners), f"Accuracy = {percent(best_score)} (parmi {len(table)} modèle(s) entraîné(s))")

    with st.container(key="card_table"):
        st.subheader("Tableau des performances (%)")
        shown = table.copy()
        shown[shown.columns[1:]] = (100 * shown[shown.columns[1:]]).round(1)
        st.dataframe(shown, hide_index=True)
        st.caption("Precision, Recall et F1-score : moyennes macro.")

    long = table.melt(id_vars="Modèle", var_name="Métrique", value_name="Score")
    long["Score"] *= 100
    figure = px.bar(long, x="Modèle", y="Score", color="Métrique", barmode="group",
                    title="Graphique comparatif", labels={"Score": "Score (%)"})
    figure.update_yaxes(range=[0, 100])
    plot(figure, height=430, key="comparison")
    note("Un faible écart sur un seul découpage ne prouve pas qu'un modèle est meilleur. "
         "Choisir le modèle d'après ce jeu de test donne aussi une estimation optimiste.", "yellow")
    next_button("Faire une prédiction →", "Prédiction")
