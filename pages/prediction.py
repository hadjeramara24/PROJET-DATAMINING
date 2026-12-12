"""Page Prédiction d'une nouvelle observation."""
import numpy as np
import pandas as pd
import streamlit as st

from utils.data_processing import apply_data_ops, standardize_categories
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
    prep = result["preprocessor"]
    ops = result.get("data_ops", {})
    features = apply_data_ops(st.session_state["df"][prep.columns], {"types": ops.get("types", {})})
    mappings = ops.get("category_maps", {})

    # La clé du formulaire change avec le dataset : les anciennes saisies ne sont pas réutilisées.
    dataset_id = st.session_state["file_info"]["id"][1][:8]
    with st.form(f"form_{dataset_id}"):
        values = {}
        grid = st.columns(3)
        for i, column in enumerate(features.columns):
            series = features[column].dropna()
            key = f"input_{dataset_id}_{column}"
            with grid[i % 3]:
                if column in prep.numeric:
                    integer = bool(len(series)) and bool(np.all(np.mod(series, 1) == 0))
                    default = float(series.median()) if len(series) else 0.0
                    values[column] = st.number_input(
                        column, value=float(round(default)) if integer else default,
                        step=1.0 if integer else 0.1, format="%.0f" if integer else "%.4f", key=key,
                        help=f"Dans le dataset : de {series.min():g} à {series.max():g}" if len(series) else None)
                else:
                    originals = pd.Series(series.unique())
                    labels = standardize_categories(originals, mappings.get(column, {}))
                    # L'interface affiche le nom standardisé, puis transmet une valeur originale au modèle.
                    options = {str(label): original for original, label in zip(originals, labels)}
                    selected = st.selectbox(column, sorted(options) or ["inconnu"], key=key)
                    values[column] = options.get(selected, selected)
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
