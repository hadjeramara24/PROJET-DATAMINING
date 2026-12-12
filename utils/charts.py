"""Graphiques partagés par plusieurs pages."""
import plotly.express as px
import plotly.graph_objects as go

from utils.metrics import roc_data
from utils.ui import MUTED, PALETTE, PANEL, PINK, VIOLET, kpis, percent, plot, TEXT, YELLOW


def metric_cards(metrics):
    colors = [VIOLET, PINK, YELLOW, TEXT]
    kpis([(name, percent(value), "Jeu de test" if name == "Accuracy" else "Moyenne macro", color)
          for (name, value), color in zip(metrics.items(), colors)])


def confusion_chart(result, key):
    labels = [str(c) for c in result["labels"]]
    figure = px.imshow(result["confusion"], x=labels, y=labels, text_auto=True, aspect="auto",
                       color_continuous_scale=[PANEL, "#6F60A8", VIOLET],
                       labels={"x": "Classe prédite", "y": "Classe réelle", "color": "Effectif"})
    figure.update_layout(title="Matrice de confusion")
    figure.update_xaxes(type="category")
    figure.update_yaxes(type="category")
    plot(figure, key=key)


def correlation_chart(matrix, key, heading="Matrice de corrélation"):
    figure = px.imshow(matrix, text_auto=".2f" if len(matrix) <= 15 else False, zmin=-1, zmax=1,
                       aspect="auto", color_continuous_scale=[PINK, PANEL, VIOLET])
    figure.update_layout(title=heading)
    plot(figure, height=max(420, 34 * len(matrix)), key=key)


def roc_chart(result, key):
    """Renvoie False si la courbe n'est pas calculable."""
    curves = roc_data(result["y_test"], result["proba"], result["classes"])
    if not curves:
        return False
    figure = go.Figure()
    for i, c in enumerate(curves):
        figure.add_trace(go.Scatter(x=c["fpr"], y=c["tpr"], mode="lines",
                                    name=f"Classe {c['classe']} (AUC = {c['auc']:.3f})",
                                    line={"width": 3, "color": PALETTE[i % len(PALETTE)]}))
    figure.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Hasard",
                                line={"dash": "dash", "color": MUTED}))
    figure.update_layout(title=f"Courbe ROC — {result['name']}",
                         xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                         legend={"orientation": "h", "y": -0.22})
    plot(figure, height=460, key=key)
    mean_auc = sum(c["auc"] for c in curves) / len(curves)
    if len(result["classes"]) == 2:
        kpis([("AUC", f"{curves[0]['auc']:.3f}", f"Classe positive : {curves[0]['classe']}", YELLOW)])
    else:
        kpis([("AUC macro (un contre tous)", f"{mean_auc:.3f}",
               f"Moyenne de {len(curves)} classes", YELLOW)])
    return True
