"""Prétraitement progressif avec séparation train/test configurable."""
import pandas as pd
import streamlit as st
from utils.data_processing import Preprocessor, prepare_xy, split_data
from utils.state import reset_models
from utils.ui import dataset_chip, next_button, note, require_data, require_target, stepper, title

DEFAULT = {"missing": "Médiane", "encoding": "onehot", "scaler": "standard",
           "outliers": "none", "test_size": 0.30, "missing_by_column": {},
           "data_ops": {"types": {}, "drop": [], "duplicates": True, "category_maps": {}}}


def _init():
    if st.session_state.get("prep_config") is None:
        st.session_state["prep_config"] = {**DEFAULT, "data_ops": {**DEFAULT["data_ops"]}}


def _preview(before, after, label):
    st.markdown(f"**Comparaison avant / après — {label}**")
    a, b = st.columns(2)
    with a:
        st.caption("Avant")
        st.dataframe(before.head(8), use_container_width=True)
    with b:
        st.caption("Après")
        st.dataframe(after.head(8), use_container_width=True)


def show():
    title("Prétraitement des données", "Appliquez les opérations progressivement. Les paramètres statistiques sont ajustés sur le train uniquement.")
    if not require_data() or not require_target(): return
    _init()
    df, target = st.session_state["df"].copy(), st.session_state["target"]
    cfg = st.session_state["prep_config"]
    ops = cfg["data_ops"]
    dataset_chip(); stepper(["Importer", "Explorer", "Prétraiter", "Classifier", "Évaluer", "Prédire"], "Prétraiter", ["Importer", "Explorer"])
    note(f"Variable cible protégée : {target}. Elle ne sera ni supprimée ni transformée.")

    st.subheader("1. Découpage apprentissage / test")
    test_pct = st.slider("Partie réservée au test (%)", 10, 30, int(cfg.get("test_size", .30)*100), 5)
    cfg["test_size"] = test_pct / 100
    st.write(f"**Train : {100-test_pct}%** · **Test : {test_pct}%**")
    st.caption("Le découpage est stratifié lorsque la distribution des classes le permet. Le test reste indépendant du calcul des paramètres de prétraitement.")

    st.divider(); st.subheader("2. Traitement des types")
    type_map = {"Conserver": None, "int": "int", "float": "float", "string": "string", "category": "category"}
    with st.expander("Choisir un type pour chaque attribut", expanded=True):
        for col in df.columns:
            if col == target: continue
            current = ops["types"].get(col, "Conserver")
            choice = st.selectbox(f"{col} · type actuel : {df[col].dtype}", list(type_map), index=list(type_map).index(current) if current in type_map else 0, key=f"dtype_{col}")
            if type_map[choice] is None: ops["types"].pop(col, None)
            else: ops["types"][col] = type_map[choice]
        if st.button("Appliquer les changements de types", key="apply_types"):
            after = df.copy()
            for c, t in ops["types"].items():
                try:
                    after[c] = pd.to_numeric(after[c], errors="coerce").round().astype("Int64") if t == "int" else (pd.to_numeric(after[c], errors="coerce") if t == "float" else after[c].astype(t))
                except (ValueError, TypeError): st.warning(f"Conversion impossible pour {c}.")
            _preview(df, after, "Types"); st.session_state["prep_config"] = cfg; reset_models()

    st.divider(); st.subheader("3. Traitement des attributs")
    removable = [c for c in df.columns if c != target]
    drops = st.multiselect("Attributs à supprimer (inutiles ou redondants)", removable, default=[c for c in ops["drop"] if c in removable], help="Exemple : supprimer price_anuel si price_anuel = price × 12 et que cette information est déjà portée par price.")
    if st.button("Appliquer la suppression des attributs"):
        ops["drop"] = drops; after = df.drop(columns=drops); _preview(df, after, "Attributs"); st.session_state["prep_config"] = cfg; reset_models()

    st.divider(); st.subheader("4. Lignes dupliquées")
    dup = df.duplicated(keep="first")
    st.write(f"Lignes dupliquées : **{int(dup.sum())}**")
    if dup.any(): st.dataframe(df.loc[df.duplicated(keep=False)])
    else: note("Aucune ligne dupliquée.")
    remove_dups = st.checkbox("Supprimer les lignes dupliquées avant le découpage", value=ops.get("duplicates", True))
    if st.button("Appliquer le traitement des doublons"):
        ops["duplicates"] = remove_dups; after = df.drop_duplicates() if remove_dups else df.copy(); _preview(df, after, "Doublons"); st.session_state["prep_config"] = cfg; reset_models()

    st.divider(); st.subheader("5. Standardisation catégorielle / fusion de classes")
    cats = [c for c in df.select_dtypes(exclude="number").columns if c != target]
    if cats:
        col = st.selectbox("Attribut catégoriel", cats, key="merge_col")
        vals = sorted(df[col].dropna().astype(str).unique())
        if len(vals) >= 2:
            selected = st.multiselect("Classes à fusionner", vals, key="merge_values")
            keep_value = st.selectbox("Nom de classe à conserver", selected or vals, key="merge_keep")
            if st.button("Appliquer la fusion"):
                mapping = {v: keep_value for v in selected if v != keep_value}
                ops["category_maps"].setdefault(col, {}).update(mapping)
                after = df.copy(); after[col] = after[col].replace(mapping); _preview(df, after, f"Fusion de {col}"); st.session_state["prep_config"] = cfg; reset_models()
    else: note("Aucun attribut catégoriel disponible.")

    st.divider(); st.subheader("6. Valeurs manquantes")
    st.caption("Choisissez une méthode indépendamment pour chaque attribut. L'imputation est ajustée sur le train puis appliquée au test.")
    for col in [c for c in df.columns if c != target and df[c].isna().any()]:
        numeric = pd.api.types.is_numeric_dtype(df[col])
        methods = ["Supprimer les lignes", "Moyenne", "Médiane", "Mode"] if numeric else ["Supprimer les lignes", "Mode"]
        default = cfg["missing_by_column"].get(col, "Médiane" if numeric else "Mode")
        method = st.selectbox(f"{col} ({int(df[col].isna().sum())} manquantes)", methods, index=methods.index(default) if default in methods else 0, key=f"missing_{col}")
        cfg["missing_by_column"][col] = method
    if st.button("Appliquer les choix de valeurs manquantes"):
        st.session_state["prep_config"] = cfg; reset_models(); note("Choix enregistrés. La suppression/imputation sera exécutée séparément sur train et test pendant l'entraînement.")

    st.divider(); st.subheader("7. Encodage des variables catégorielles")
    cfg["encoding"] = st.radio("Méthode", ["onehot", "label"], index=0 if cfg["encoding"] == "onehot" else 1, format_func=lambda x: "One-Hot Encoding" if x == "onehot" else "Label Encoding", horizontal=True)
    if st.button("Appliquer l'encodage"):
        st.session_state["prep_config"] = cfg; reset_models(); note("Encodage configuré. L'encodeur sera ajusté sur le train uniquement.")

    st.divider(); st.subheader("8. Normalisation")
    cfg["scaler"] = st.selectbox("Méthode de normalisation", ["Aucune", "standard", "minmax"], index=["Aucune", "standard", "minmax"].index(cfg["scaler"] if cfg["scaler"] else "Aucune"), format_func=lambda x: {"Aucune":"Ne pas normaliser", "standard":"StandardScaler", "minmax":"MinMaxScaler"}[x])
    if st.button("Appliquer la normalisation"):
        if cfg["scaler"] == "Aucune": cfg["scaler"] = None
        st.session_state["prep_config"] = cfg; reset_models(); note("Normalisation configurée : paramètres calculés sur le train uniquement.")

    st.divider(); st.subheader("9. Valeurs aberrantes (IQR)")
    cfg["outliers"] = st.radio("Action", ["none", "cap", "remove"], horizontal=True, index=["none","cap","remove"].index(cfg["outliers"]), format_func=lambda x: {"none":"Conserver", "cap":"Plafonner aux bornes IQR", "remove":"Supprimer les lignes"}[x])
    if st.button("Appliquer le traitement des outliers"):
        st.session_state["prep_config"] = cfg; reset_models(); note("Méthode configurée. Les bornes IQR seront calculées sur le train uniquement.")

    st.divider()
    if st.button("Enregistrer le workflow de prétraitement", type="primary"):
        if cfg["scaler"] == "Aucune": cfg["scaler"] = None
        st.session_state["prep_config"] = cfg; st.session_state["prep_report"] = {"config": cfg}; reset_models(); st.success("Configuration enregistrée. Vous pouvez lancer les classifications.")
    if st.session_state.get("prep_report"):
        note(f"Découpage actif : {100-test_pct}% train / {test_pct}% test. Toute modification du workflow nécessite de réentraîner les modèles.")
        show_workflow_preview(df, target, cfg)
    next_button("Continuer vers la classification →", "Classification")


def show_workflow_preview(df, target, cfg):
    """Aperçu réel des étapes ajustées sur la partition train uniquement."""
    st.subheader("Comparaison des étapes appliquées (aperçu train)")
    try:
        data = df.copy()
        ops = cfg.get("data_ops", {})
        for col, dtype in ops.get("types", {}).items():
            if col not in data.columns or col == target: continue
            if dtype == "int": data[col] = pd.to_numeric(data[col], errors="coerce").round().astype("Int64")
            elif dtype == "float": data[col] = pd.to_numeric(data[col], errors="coerce")
            elif dtype == "string": data[col] = data[col].astype("string")
            elif dtype == "category": data[col] = data[col].astype("category")
        drops = [c for c in ops.get("drop", []) if c in data.columns and c != target]
        if drops: data = data.drop(columns=drops)
        if ops.get("duplicates", True): data = data.drop_duplicates()
        for col, mapping in ops.get("category_maps", {}).items():
            if col in data.columns: data[col] = data[col].replace(mapping)
        X, y = prepare_xy(data, target, st.session_state.get("target_bins"), drop_missing=False)
        X_train, X_test, y_train, y_test = split_data(X, y, cfg.get("test_size", .30))
        for col, method in cfg.get("missing_by_column", {}).items():
            if method == "Supprimer les lignes" and col in X_train.columns:
                keep_train, keep_test = X_train[col].notna(), X_test[col].notna()
                X_train, y_train = X_train.loc[keep_train], y_train.loc[keep_train]
                X_test, y_test = X_test.loc[keep_test], y_test.loc[keep_test]
        clean_cfg = {k: cfg.get(k) for k in ("missing", "encoding", "scaler", "outliers")}
        prep = Preprocessor(**clean_cfg)
        prep.missing_by_column = {c:m for c,m in cfg.get("missing_by_column", {}).items() if m != "Supprimer les lignes"}
        outputs, y_fit = prep.fit_transform(X_train, y_train)
        with st.expander("Étape 1 — Données après types, attributs, doublons et fusion catégorielle", expanded=False):
            st.dataframe(X_train.head(8), use_container_width=True)
        with st.expander("Étape 2 — Valeurs manquantes et outliers (train)", expanded=True):
            _preview(X_train, outputs["clean"], "Nettoyage train")
        with st.expander("Étape 3 — Encodage (train)", expanded=False):
            _preview(outputs["clean"], outputs["encoded"], "Encodage train")
        with st.expander("Étape 4 — Normalisation (train)", expanded=False):
            _preview(outputs["encoded"], outputs["final"], "Normalisation train")
        st.caption(f"Aperçu calculé sur {len(X_train)} lignes d'apprentissage. Le jeu test ({len(X_test)} lignes avant transformations) n'intervient pas dans le fit des imputeurs, encodeurs, bornes IQR ou scalers.")
    except (ValueError, TypeError, KeyError) as exc:
        st.warning(f"Aperçu indisponible : {exc}")
