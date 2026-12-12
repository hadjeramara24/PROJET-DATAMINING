"""Page Évaluation détaillée."""
import plotly.express as px
import streamlit as st

from utils.charts import confusion_chart, metric_cards, roc_chart
from utils.metrics import report_table
from utils.ui import next_button, note, plot, require_data, require_models, title


def show():
    title("Évaluation", "Analysez en détail les performances sur le jeu de test.")
    if not require_data() or not require_models():
        return
    results = st.session_state["results"]
    names = list(results)
    last = st.session_state["last_model"]
    # La clé dépend du dernier modèle : il redevient le choix par défaut après un entraînement.
    name = st.selectbox("Modèle évalué (par défaut : le dernier entraîné)", names,
                        index=names.index(last), key=f"evaluation_{last}")
    result = results[name]
    metric_cards(result["metrics"])

    left, right = st.columns(2)
    with left:
        confusion_chart(result, "cm_eval")
    with right:
        values = {"Métrique": list(result["metrics"]),
                  "Score": [100 * v for v in result["metrics"].values()]}
        figure = px.bar(values, x="Métrique", y="Score", color="Métrique", title="Performances (%)")
        figure.update_yaxes(range=[0, 100])
        figure.update_layout(showlegend=False)
        plot(figure, key="performance")

    with st.container(key="card_report"):
        st.subheader("Classification report")
        st.dataframe(report_table(result["y_test"], result["y_pred"], result["labels"]).round(3))

    if not roc_chart(result, "roc_eval"):
        note("Courbe ROC non applicable avec ce jeu de test.", "yellow")
    elif name != "Naïve Bayes":
        st.caption("Pour KNN et les arbres, les probabilités sont des proportions : "
                   "la courbe peut comporter peu de points.")
    next_button("Comparer les modèles →", "Comparaison")
