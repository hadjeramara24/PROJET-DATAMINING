"""Gestion centralisée de st.session_state (communication entre les pages)."""
import streamlit as st

from utils.models import MODEL_KEYS

DEFAULTS = {
    "df": None, "df_processed": None, "file_info": None, "target": None, "target_bins": None,
    "prep_config": None, "prep_report": None, "prep_choices": None,
    "X_train": None, "X_test": None, "y_train": None, "y_test": None,
    "knn_model": None, "naive_bayes_model": None, "c45_model": None, "cart_model": None,
    "results": {}, "last_model": None, "prediction_count": 0,
}


def init_state():
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = {} if key == "results" else value


def keep(key, value):
    """Initialise un widget à clé sans changer sa valeur par défaut entre deux exécutions
    (sinon Streamlit peut perdre un clic). Les clés de widgets commencent par « w_ »."""
    if key not in st.session_state:
        st.session_state[key] = value
    return key


def reset_models():
    st.session_state["results"] = {}
    st.session_state["last_model"] = None
    st.session_state["prediction_count"] = 0
    for key in list(MODEL_KEYS.values()) + ["X_train", "X_test", "y_train", "y_test"]:
        st.session_state[key] = None


def reset_preprocessing():
    for key in ["df_processed", "prep_config", "prep_report"]:
        st.session_state[key] = None
    reset_models()


def set_dataset(df, info):
    for key in [k for k in st.session_state if str(k).startswith("w_")]:
        del st.session_state[key]
    st.session_state.update(df=df, file_info=info, target=None, target_bins=None, prep_choices=None)
    reset_preprocessing()


def save_result(result):
    name = result["name"]
    st.session_state["results"] = {**st.session_state["results"], name: result}
    st.session_state[MODEL_KEYS[name]] = result["model"]
    st.session_state["last_model"] = name
    X_train, X_test, y_train, y_test = result["split"]
    st.session_state.update(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
