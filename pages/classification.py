"""Page Classification : l'affichage s'adapte à l'algorithme sélectionné."""
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.charts import confusion_chart, correlation_chart, metric_cards, roc_chart
from utils.models import (DEFAULT_PARAMS, MODEL_NAMES, c45_to_dot, cart_nodes, cart_to_dot,
                          train_model)
from utils.state import keep, save_result
from utils.ui import (PINK, VIOLET, YELLOW, hero, next_button, note, plot, require_data,
                      require_target, title)

DESCRIPTIONS = {
    "KNN": "Classe une observation par le vote de ses K plus proches voisins.",
    "Naïve Bayes": "Modèle probabiliste (GaussianNB) qui suppose les variables indépendantes "
                   "conditionnellement à la classe, et gaussiennes.",
    "C4.5": "Arbre construit avec le ratio de gain (implémentation dédiée en Python).",
    "CART": "Arbre binaire construit avec l'indice de Gini (scikit-learn).",
}


def show():
    title("Classification", "Choisissez un algorithme, réglez ses paramètres et lancez l'entraînement.")
    if not require_data() or not require_target():
        return
    if st.session_state["prep_config"] is None:
        st.warning("⚠️ Veuillez d'abord appliquer le prétraitement.")
        next_button("⚙️ Aller au prétraitement", "Prétraitement")
        return

    name = st.radio("Algorithme", MODEL_NAMES, horizontal=True, key="algorithm_choice")
    note(DESCRIPTIONS[name])
    with st.container(key="card_params"):
        st.subheader(f"Paramètres · {name}")
        params = parameter_widgets(name)
        test_pct = int(st.session_state["prep_config"].get("test_size", 0.30) * 100)
        st.caption(f"Découpage configuré : {100-test_pct} % entraînement / {test_pct} % test (graine 42).")
        if st.button(f"⚡ Lancer {name}", type="primary"):
            try:
                with st.spinner("Entraînement en cours…"):
                    result = train_model(name, st.session_state["df"], st.session_state["target"],
                                         st.session_state["target_bins"],
                                         st.session_state["prep_config"], params)
                save_result(result)
                st.success(f"✓ {name} entraîné avec succès.")
            except ValueError as error:
                st.error(f"⚠️ Entraînement impossible : {error}")
                return

    result = st.session_state["results"].get(name)
    if result is None:
        note(f"Lancez {name} pour afficher ses résultats.", "yellow")
        return

    st.header(f"Résultats · {name}")
    if result["params"] != {**DEFAULT_PARAMS[name], **params}:
        note("Les paramètres ont changé : relancez le modèle pour actualiser les résultats.", "yellow")
    st.caption(f"Entraînement : {len(result['split'][2])} lignes · Test : {len(result['y_test'])} lignes · Test = {int(result.get('test_size', .3)*100)} %")
    removed_train, removed_test = result.get("outlier_removals", (0, 0))
    if removed_train or removed_test:
        st.caption(f"Règles de suppression des outliers · {removed_train} lignes écartées du Train et "
                   f"{removed_test} du Test.")
    metric_cards(result["metrics"])
    {"KNN": show_knn, "Naïve Bayes": show_naive_bayes, "C4.5": show_c45, "CART": show_cart}[name](result)

    with st.expander("Voir les prédictions sur le jeu de test"):
        table = result["X_test_raw"].copy()
        table["Classe réelle"] = result["y_test"]
        table["Classe prédite"] = result["y_pred"]
        st.dataframe(table)
    next_button("Évaluer ce modèle →", "Évaluation")


def parameter_widgets(name):
    saved = st.session_state["results"].get(name)
    p = saved["params"] if saved else DEFAULT_PARAMS[name]
    if name == "KNN":
        modes = ["Meilleur K automatique (1 à 15)", "K choisi manuellement"]
        mode = st.radio("Choix de K", modes, key=keep("w_k_mode", modes[0 if p["auto_k"] else 1]))
        auto = mode == modes[0]
        k = p["k"]
        if not auto:
            k = st.slider("K", 1, 15, key=keep("w_k", p["k"]))
        return {"auto_k": auto, "k": k}
    if name == "Naïve Bayes":
        st.caption("GaussianNB avec ses paramètres par défaut.")
        return {}
    first, second = st.columns(2)
    depth = first.slider("Profondeur maximale", 1, 8, key=keep(f"w_depth_{name}", p["max_depth"]))
    leaf = second.slider("Observations minimales par branche", 1, 30,
                         key=keep(f"w_leaf_{name}", p["min_leaf"]))
    if name == "CART":
        alpha = st.number_input("Alpha d'élagage (ccp_alpha)", min_value=0.0, max_value=0.5,
                                step=0.005, format="%.3f",
                                key=keep("w_alpha", float(p["ccp_alpha"])))
        return {"max_depth": depth, "min_leaf": leaf, "ccp_alpha": alpha}
    prune = st.checkbox("Élagage pessimiste", key=keep("w_prune", p["prune"]))
    confidence = st.slider("Facteur de confiance", 0.05, 0.50, step=0.05,
                           key=keep("w_confidence", p["confidence"]))
    mdl = st.checkbox("Correction MDL du gain des attributs numériques (C4.5 version 8)",
                      key=keep("w_mdl", p["mdl"]))
    return {"max_depth": depth, "min_leaf": leaf, "prune": prune, "confidence": confidence, "mdl": mdl}


# ---------------------------------------------------------------- KNN
def show_knn(result):
    extras = result["extras"]
    if "k_scores" in extras:
        scores = extras["k_scores"]
        hero("🏆 Meilleur K", f"K = {extras['k']}",
             f"Accuracy en validation croisée = {100 * extras['best_cv_accuracy']:.1f} %")
        figure = px.line(scores.assign(Pourcent=100 * scores["Accuracy"]), x="K", y="Pourcent",
                         markers=True, title="Accuracy en fonction de K",
                         labels={"Pourcent": "Accuracy (%)"})
        figure.add_scatter(x=[extras["k"]], y=[100 * extras["best_cv_accuracy"]], mode="markers",
                           marker={"size": 17, "color": YELLOW}, name="Meilleur K")
        figure.update_xaxes(dtick=1)
        plot(figure, key="k_curve")
        note("K est choisi par validation croisée sur l'entraînement : le jeu de test reste réservé "
             "à l'évaluation finale. Les deux accuracy peuvent donc différer. En cas d'égalité, "
             "le plus petit K est retenu.", "yellow")
    else:
        hero("K utilisé (choix manuel)", f"K = {extras['k']}", "Activez le mode automatique pour chercher le meilleur K.")
    confusion_chart(result, "cm_knn")


# ---------------------------------------------------------------- Naïve Bayes
def show_naive_bayes(result):
    matrix = result["extras"]["correlation"]
    if len(matrix) >= 2:
        correlation_chart(matrix, "corr_nb")
        st.caption("Calculée sur les variables numériques brutes de l'entraînement. De fortes "
                   "corrélations signalent que l'hypothèse d'indépendance est fragile "
                   "(la matrice globale ne la teste pas par classe).")
    else:
        note("Matrice de corrélation indisponible : moins de 2 variables numériques.", "yellow")
    if not roc_chart(result, "roc_nb"):
        note("Courbe ROC non calculable avec les classes présentes dans le jeu de test.", "yellow")
    confusion_chart(result, "cm_nb")


# ---------------------------------------------------------------- C4.5
def show_c45(result):
    model = result["model"]
    root = model.root
    if not root["children"]:
        note("L'arbre se réduit à une feuille : aucune séparation utile ou tout a été élagué. "
             "Réduisez le minimum par branche ou désactivez l'élagage.", "yellow")
    else:
        split = root["split"]
        st.subheader(f"Pourquoi « {split['attribute']} » à la racine ?")
        values = [("Entropy", root["entropy"], VIOLET), ("Information Gain", split["gain"], PINK),
                  ("Split Info", split["split_info"], YELLOW), ("Gain Ratio", split["gain_ratio"], VIOLET)]
        for column, (label, value, color) in zip(st.columns(4), values):
            with column:
                hero(label, f"{value:.4f}", "", color)
        note(f"Parmi les attributs dont le gain est au moins égal au gain moyen ({split['mean_gain']:.4f}), "
             f"« {split['attribute']} » a le meilleur Gain Ratio.")
    with st.expander("📘 Les formules"):
        st.latex(r"Entropy(S)=-\sum_i p_i\log_2 p_i")
        st.latex(r"Gain(S,A)=Entropy(S)-\sum_v \frac{|S_v|}{|S|}Entropy(S_v)")
        st.latex(r"SplitInfo(S,A)=-\sum_v \frac{|S_v|}{|S|}\log_2\frac{|S_v|}{|S|}")
        st.latex(r"GainRatio(S,A)=\frac{Gain(S,A)}{SplitInfo(S,A)}")
        st.markdown("Pour un attribut numérique, le meilleur seuil est celui de gain maximal. "
                    "La correction MDL retire log₂(N − 1) / |S| au gain, "
                    "N étant le nombre de valeurs distinctes.")

    st.subheader("🌳 Arbre de décision C4.5")
    st.graphviz_chart(c45_to_dot(model))
    if model.prune:
        st.caption("Élagage pessimiste par remplacement de sous-arbre (sans « subtree raising »).")

    nodes = model.internal_nodes()
    if not nodes:
        return
    st.subheader("Calculs à chaque étape")
    index = st.selectbox("Nœud à expliquer", range(len(nodes)),
                         format_func=lambda i: f"{i + 1}. {nodes[i][2]} → {nodes[i][0]['split']['attribute']}")
    node = nodes[index][0]
    st.markdown(f"**Entropy = {node['entropy']:.4f}** · {node['n']} observations")
    rows = [{"Attribut": c["attribute"], "Seuil": "catégoriel" if c["threshold"] is None else f"{c['threshold']:.4g}",
             "Gain brut": c["raw_gain"], "Correction MDL": c["penalty"], "Information Gain": c["gain"],
             "Split Info": c["split_info"], "Gain Ratio": c["gain_ratio"],
             "Gain ≥ moyenne": "Oui" if c["eligible"] else "Non",
             "Choisi": "✓" if c["attribute"] == node["split"]["attribute"] else ""}
            for c in node["candidates"]]
    st.dataframe(pd.DataFrame(rows).round(4), hide_index=True)


# ---------------------------------------------------------------- CART
def show_cart(result):
    model, features = result["model"], result["features"]
    nodes = cart_nodes(model, features)
    if not nodes:
        note("L'arbre se réduit à une feuille. Réduisez alpha ou le minimum par branche.", "yellow")
    else:
        root = nodes[0]
        st.subheader(f"Comment CART choisit « {root['Attribut']} »")
        first, second = st.columns(2)
        with first:
            hero("Gini Index (racine)", f"{root['Gini parent']:.4f}", f"{root['n']} observations")
        with second:
            hero("Δ Gini", f"{root['Δ Gini']:.4f}", f"Seuil : {root['Seuil']:.4g}", PINK)
        note(f"Δ Gini = {root['Gini parent']:.4f} − ({root['n gauche']}/{root['n']}) × {root['Gini gauche']:.4f} "
             f"− ({root['n droite']}/{root['n']}) × {root['Gini droite']:.4f} = {root['Δ Gini']:.4f}. "
             "CART teste les seuils de chaque variable et garde la plus forte baisse d'impureté.")
    with st.expander("📘 Les formules"):
        st.latex(r"Gini(S)=1-\sum_i p_i^2")
        st.latex(r"\Delta Gini=Gini(S)-\frac{|S_G|}{|S|}Gini(S_G)-\frac{|S_D|}{|S|}Gini(S_D)")
    candidates = result["extras"]["root_candidates"]
    if len(candidates):
        st.subheader("Meilleure séparation de chaque variable à la racine")
        st.dataframe(candidates.round(4), hide_index=True)
        st.caption("En cas d'égalité de Δ Gini, scikit-learn peut retenir une autre des variables ex æquo. "
                   "Les seuils portent sur les valeurs encodées, non normalisées.")

    st.subheader("🌳 Arbre de décision CART")
    st.graphviz_chart(cart_to_dot(model, features))
    if nodes:
        st.subheader("Gini Index et Δ Gini de chaque séparation")
        st.dataframe(pd.DataFrame(nodes).drop(columns="Nœud").round(4), hide_index=True)
