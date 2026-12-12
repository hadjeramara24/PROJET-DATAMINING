"""Page Prédiction d'une nouvelle observation."""
import numpy as np
import pandas as pd
import streamlit as st

from utils.data_processing import column_types
from utils.models import predict_one
from utils.ui import PINK, VIOLET, hero, note, percent, require_data, require_models, title


def show():
    title("Prédiction", "Saisissez les caractéristiques d'une nouvelle observation.")
    if not require_data() or not require_models():
        return
    results = st.session_state["results"]
    names = list(results)
    last = st.session_state["last_model"]
    name = st.selectbox("Modèle utilisé", names, index=names.index(last), key=f"prediction_{last}")
    result = results[name]
    features = st.session_state["df"].drop(columns=[st.session_state["target"]]).copy()
    ops = result.get("data_ops", {})
    for col, dtype in ops.get("types", {}).items():
        if col in features.columns:
            if dtype in ("int", "float"): features[col] = pd.to_numeric(features[col], errors="coerce")
            elif dtype == "string": features[col] = features[col].astype("string")
            elif dtype == "category": features[col] = features[col].astype("category")
    for col, mapping in ops.get("category_maps", {}).items():
        if col in features.columns: features[col] = features[col].replace(mapping)
    features = features[result["preprocessor"].columns]
    numeric = column_types(features)[0]

    # La clé du formulaire change avec le dataset : les anciennes saisies ne sont pas réutilisées.
    dataset_id = st.session_state["file_info"]["id"][1][:8]
    with st.form(f"form_{dataset_id}"):
        values = {}
        grid = st.columns(3)
        for i, column in enumerate(features.columns):
            series = features[column].dropna()
            key = f"input_{dataset_id}_{column}"
            with grid[i % 3]:
                if column in numeric:
                    integer = bool(len(series)) and bool(np.all(np.mod(series, 1) == 0))
                    default = float(series.median()) if len(series) else 0.0
                    values[column] = st.number_input(
                        column, value=float(round(default)) if integer else default,
                        step=1.0 if integer else 0.1, format="%.0f" if integer else "%.4f", key=key,
                        help=f"Dans le dataset : de {series.min():g} à {series.max():g}" if len(series) else None)
                else:
                    options = sorted(series.astype(str).unique()) or ["inconnu"]
                    values[column] = st.selectbox(column, options, key=key)
        submitted = st.form_submit_button("🎯 Prédire", type="primary")

    if submitted:
        predicted, probabilities, path = predict_one(result, pd.DataFrame([values]))
        st.session_state["prediction_count"] += 1
        probability = probabilities[predicted]
        hero("RÉSULTAT DE LA PRÉDICTION", f"Classe : {predicted}",
             f"Probabilité : {percent(probability)} · Modèle : {name}",
             PINK if result["classes"].index(predicted) == 1 else VIOLET)
        with st.container(key="card_probabilities"):
            st.subheader("Probabilités de chaque classe")
            for label, value in probabilities.items():
                st.progress(float(min(max(value, 0.0), 1.0)), text=f"{label} : {percent(value)}")
        if path:
            st.subheader("Chemin de décision")
            for step in path:
                note(step)
        note("Probabilité estimée par le modèle (non calibrée) : ce n'est pas une garantie. "
             "Résultat à usage pédagogique.", "yellow")
