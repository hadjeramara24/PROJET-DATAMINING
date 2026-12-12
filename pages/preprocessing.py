"""Prétraitement progressif avec séparation train/test configurable."""
from copy import deepcopy

import pandas as pd
import streamlit as st
from utils.data_processing import (
    column_types, convert_column_type, make_preprocessor, make_target, prepare_workflow_split,
    standardize_categories, suggest_category_groups,
)
from utils.outliers import DEFAULT_RARITY_THRESHOLD, METHODS, fit_outlier_training, outlier_profile
from utils.state import reset_models
from utils.ui import dataset_chip, next_button, note, require_data, require_target, stepper, title

DEFAULT = {"missing": "Médiane", "encoding": "onehot", "scaler": "standard",
           "outliers_by_column": {}, "test_size": 0.30, "missing_by_column": {},
           "data_ops": {"types": {}, "drop": [], "duplicates": True, "category_maps": {}}}
OUTLIER_LABELS = {
    "none": "Aucune action",
    "remove": "Supprimer les lignes concernées",
    "cap": "Plafonner aux bornes IQR (winsorisation)",
    "median": "Remplacer par la médiane du Train",
    "other": "Regrouper dans « Other »",
    "mode": "Remplacer par la modalité la plus fréquente du Train",
}


def _init():
    if st.session_state.get("prep_config") is None:
        st.session_state["prep_config"] = deepcopy(DEFAULT)


def _preview(before, after, label):
    st.markdown(f"**Comparaison avant / après — {label}**")
    a, b = st.columns(2)
    with a:
        st.caption("Avant")
        st.dataframe(before.head(8))
    with b:
        st.caption("Après")
        st.dataframe(after.head(8))


def _save_category_map(series, col, target, ops, mapping):
    if any(not label for label in mapping.values()):
        st.warning("Renseignez un nom standardisé pour chaque modalité cochée.")
        return
    mapping = {value: label for value, label in mapping.items() if value != label}
    if col == target:
        standardized = standardize_categories(series, mapping)
        if make_target(standardized.dropna()).nunique() < 2:
            st.warning("La variable cible doit conserver au moins deux classes distinctes.")
            return
    maps = ops.setdefault("category_maps", {})
    if mapping == maps.get(col, {}):
        st.success("Correspondances validées.")
        return
    if mapping:
        maps[col] = mapping
    else:
        maps.pop(col, None)
    reset_models()
    st.rerun()


def _show_standardization(df, target, ops):
    _, raw_categorical = column_types(df)
    types = ops["types"]
    categorical = [
        col for col in df.columns
        if col not in ops["drop"] and (
            types.get(col) in ("string", "category")
            or (col in raw_categorical and types.get(col) not in ("int", "float"))
        )
    ]
    if not categorical:
        note("Aucun attribut catégoriel disponible.")
        return

    col = st.selectbox("Attribut catégoriel", categorical, key="w_standardization_column",
                       format_func=lambda name: f"{name} (cible)" if name == target else name)
    series = convert_column_type(df[col], types.get(col))
    counts = series.value_counts()
    values = counts[counts.gt(0)].index.tolist()
    if not values:
        note("Cette colonne ne contient aucune modalité renseignée.")
        return

    active = ops.get("category_maps", {}).get(col, {})
    suggestions = suggest_category_groups(values, col)
    proposed = {value: label for label, group in suggestions.items() for value in group}
    reviewed = list(dict.fromkeys([*proposed, *active]))
    scope = f"w_standardization_{col!r}_{types.get(col)}_{hash(tuple(active.items()))}"
    st.caption(f"{len(values)} modalités distinctes · {len(active)} correspondances validées.")
    if reviewed:
        st.caption("Cochez les modalités à regrouper et modifiez leur nom standardisé si nécessaire. "
                   "Décochez une ligne pour conserver sa valeur originale, puis validez.")
        rows = pd.DataFrame({
            "Modalité originale": [repr(value) for value in reviewed],
            "Groupe proposé": [proposed.get(value, "") for value in reviewed],
            "Nom standardisé": [active.get(value, proposed.get(value, "")) for value in reviewed],
            "Appliquer": [value in active for value in reviewed],
        })
        with st.form(f"{scope}_review_form"):
            edited = st.data_editor(rows, key=f"{scope}_review", hide_index=True,
                                    disabled=["Modalité originale", "Groupe proposé"])
            if st.form_submit_button("Valider les regroupements"):
                mapping = {
                    value: label.strip() if isinstance(label, str) else ""
                    for value, label, approved in zip(reviewed, edited["Nom standardisé"], edited["Appliquer"])
                    if approved
                }
                _save_category_map(series, col, target, ops, mapping)
    else:
        st.caption("Aucun regroupement proposé pour cette colonne.")

    with st.expander("Définir un regroupement manuellement"):
        with st.form(f"{scope}_manual_form"):
            selected = st.multiselect("Modalités originales à regrouper", values, format_func=repr,
                                      key=f"{scope}_values")
            label = st.text_input("Nom standardisé du regroupement", key=f"{scope}_label")
            if st.form_submit_button("Valider la correspondance manuelle"):
                if selected:
                    _save_category_map(series, col, target, ops, {**active, **dict.fromkeys(selected, label.strip())})
                else:
                    st.warning("Sélectionnez les modalités à regrouper.")


def _show_outlier_profile(profile, kind):
    if kind == "numeric" and profile["bounds"] is not None:
        low, high = profile["bounds"]
        st.write(f"**{profile['count']} valeurs aberrantes** sur {profile['total']} valeurs renseignées "
                 f"({profile['count'] / profile['total']:.1%}).")
        st.dataframe(pd.DataFrame([{
            "Q1": profile["q1"], "Q3": profile["q3"], "IQR": profile["iqr"],
            "Borne inférieure": low, "Borne supérieure": high,
        }]), hide_index=True)
    elif kind == "categorical" and profile["count"]:
        counts = profile["rare"]
        st.dataframe(pd.DataFrame({
            "Modalité rare": [str(value) for value in counts.index],
            "Effectif": counts.to_numpy(),
            "Fréquence (%)": (100 * counts / profile["total"]).round(2).to_numpy(),
        }), hide_index=True)
    else:
        st.caption("Aucune valeur atypique détectée pour cet attribut.")


def _show_outliers(split, target, cfg):
    st.caption("Diagnostic calculé sur les valeurs renseignées du Train. "
               "Une modalité rare peut être valide. Les règles s’appliquent après validation.")
    if cfg.get("outliers", "none") != "none":
        st.info("L’ancienne règle IQR globale est active. La validation d’une règle par attribut la remplace.")
        if st.button("Désactiver la règle IQR globale"):
            cfg["outliers"] = "none"
            reset_models()
            st.rerun()

    numeric, categorical = column_types(split.train)
    kinds = dict.fromkeys(numeric, "numeric") | dict.fromkeys(categorical, "categorical")
    saved = cfg.get("outliers_by_column", {})
    profiles = {}
    options = {}
    for col, kind in kinds.items():
        setting = saved.get(col, {})
        profile = outlier_profile(split.train[col], kind, setting.get("unit", "percent"),
                                  setting.get("threshold", DEFAULT_RARITY_THRESHOLD))
        profiles[col] = profile
        if profile["count"] or col in saved:
            description = "numérique · valeurs aberrantes" if col in numeric else "catégoriel · modalités rares"
            name = f"{col} (cible)" if col == target else col
            options[col] = f"{name} — {description} : {profile['count']}"
    if not options:
        st.info("Le diagnostic n’a détecté aucune valeur aberrante ni modalité rare.")
        return

    col = st.selectbox("Attribut à examiner", list(options), format_func=options.get, key="w_outlier_column")
    kind = kinds[col]
    _show_outlier_profile(profiles[col], kind)
    setting = saved.get(col, {})
    current = setting.get("method", "none") if setting.get("kind") == kind else "none"
    scope = f"w_outlier_{col!r}_{kind}_{current}_{setting.get('unit')}_{setting.get('threshold')}"
    with st.form(scope):
        method = st.selectbox("Méthode de traitement", METHODS[kind], index=METHODS[kind].index(current),
                              format_func=OUTLIER_LABELS.get, key=f"{scope}_method")
        confirmed = col != target
        if col == target:
            st.caption("Le traitement de la cible peut changer ses classes ou écarter des lignes. "
                       "Le Train doit conserver au moins deux classes exploitables.")
            confirmed = st.checkbox("Je valide ce traitement sur la variable cible", key=f"{scope}_target")
        submitted = st.form_submit_button("Valider le traitement de cet attribut")
    if submitted:
        if method != "none" and not confirmed:
            st.warning("Confirmez explicitement le traitement de la variable cible.")
        else:
            updated = saved.copy()
            updated.pop(col, None)
            if method != "none":
                updated[col] = {"kind": kind, "method": method}
                if kind == "categorical":
                    updated[col].update(unit=setting.get("unit", "percent"),
                                        threshold=setting.get("threshold", DEFAULT_RARITY_THRESHOLD))
            try:
                if method != "none":
                    fit_outlier_training(split, target, updated)
            except ValueError as exc:
                st.warning(str(exc))
            else:
                cfg["outliers_by_column"], cfg["outliers"] = updated, "none"
                saved = updated
                reset_models()
                st.success(f"Traitement validé pour « {col} ».")

    if saved:
        st.caption("Traitements validés par attribut.")
        rows = []
        for name, settings in saved.items():
            if kinds.get(name) != settings["kind"]:
                continue
            threshold_label = "IQR"
            if settings["kind"] == "categorical":
                suffix = "%" if settings["unit"] == "percent" else "occurrences"
                threshold_label = f"{settings['threshold']:g} {suffix}"
            rows.append({"Attribut": name, "Méthode validée": OUTLIER_LABELS[settings["method"]],
                         "Seuil validé": threshold_label})
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        if any(settings["method"] == "remove" for settings in saved.values()):
            st.caption("Les règles de suppression filtrent le Train et le Test. Une observation à prédire "
                       "écartée par une règle sur un attribut explicatif ne reçoit pas de prédiction.")


def show():
    title("Prétraitement des données", "Appliquez les opérations progressivement. Les paramètres statistiques sont ajustés sur le train uniquement.")
    if not require_data() or not require_target(): return
    _init()
    df, target = st.session_state["df"].copy(), st.session_state["target"]
    cfg = st.session_state["prep_config"]
    ops = cfg["data_ops"]
    dataset_chip(); stepper(["Importer", "Explorer", "Prétraiter", "Classifier", "Évaluer", "Prédire"], "Prétraiter", ["Importer", "Explorer"])
    note(f"Variable cible : {target}. Vous pouvez valider ses regroupements dans Standardisation si elle est catégorielle.")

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
                    after[c] = convert_column_type(after[c], t)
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
    _show_standardization(df, target, ops)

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

    st.divider(); st.subheader("9. Traitement des outliers")
    split = None
    try:
        split = prepare_workflow_split(df, target, st.session_state.get("target_bins"), cfg)
    except (ValueError, TypeError) as exc:
        st.warning(f"Diagnostic indisponible : {exc}")
    if split is not None:
        _show_outliers(split, target, cfg)

    st.divider()
    if st.button("Enregistrer le workflow de prétraitement", type="primary"):
        if cfg["scaler"] == "Aucune": cfg["scaler"] = None
        st.session_state["prep_config"] = cfg; st.session_state["prep_report"] = {"config": cfg}; reset_models(); st.success("Configuration enregistrée. Vous pouvez lancer les classifications.")
    if st.session_state.get("prep_report") and split is not None:
        note(f"Découpage actif : {100-test_pct}% train / {test_pct}% test. Toute modification du workflow nécessite de réentraîner les modèles.")
        show_workflow_preview(split, target, cfg)
    next_button("Continuer vers la classification →", "Classification")


def show_workflow_preview(split, target, cfg):
    """Aperçu réel des étapes ajustées sur la partition train uniquement."""
    st.subheader("Comparaison des étapes appliquées (aperçu train)")
    try:
        _, treated, y_train = fit_outlier_training(split, target, cfg.get("outliers_by_column", {}))
        X_train = split.train.drop(columns=target)
        prep = make_preprocessor(cfg)
        outputs, _ = prep.fit_transform(treated.drop(columns=target), y_train)
        with st.expander("Étape 1 — Données après types, attributs, doublons et fusion catégorielle", expanded=False):
            st.dataframe(X_train.head(8))
        with st.expander("Étape 2 — Valeurs manquantes et outliers (train)", expanded=True):
            _preview(X_train, outputs["clean"], "Nettoyage train")
        with st.expander("Étape 3 — Encodage (train)", expanded=False):
            _preview(outputs["clean"], outputs["encoded"], "Encodage train")
        with st.expander("Étape 4 — Normalisation (train)", expanded=False):
            _preview(outputs["encoded"], outputs["final"], "Normalisation train")
        st.caption(f"Aperçu calculé sur {len(X_train)} lignes d’apprentissage, dont {len(treated)} après "
                   "traitement des outliers. Les paramètres sont ajustés sur le Train.")
    except (ValueError, TypeError, KeyError) as exc:
        st.warning(f"Aperçu indisponible : {exc}")
