"""Détection et traitement des outliers et modalités rares à partir du Train."""
import pandas as pd

from utils.data_processing import WorkflowSplit, apply_target_bins, column_types, iqr_mask, iqr_statistics

DEFAULT_RARITY_THRESHOLD = 5.0
METHODS = {
    "numeric": ("none", "remove", "cap", "median"),
    "categorical": ("none", "remove", "other", "mode"),
}


def outlier_profile(series, kind, unit="percent", threshold=DEFAULT_RARITY_THRESHOLD):
    values = series.dropna()
    if kind == "numeric":
        if values.empty:
            return {"count": 0, "total": 0, "bounds": None}
        stats = iqr_statistics(values)
        return {**stats, "count": int(iqr_mask(values, stats["bounds"]).sum()), "total": len(values)}

    counts = values.value_counts()
    counts = counts[counts.gt(0)]
    limit = threshold * len(values) / 100 if unit == "percent" else threshold
    rare = counts[counts.lt(limit)]
    return {"count": len(rare), "total": len(values), "rare": rare,
            "mode": counts.index[0] if len(counts) else None}


class OutlierTreatment:
    """Conserve les paramètres par colonne et applique chaque règle aux valeurs d'origine."""

    def __init__(self, train, settings):
        self.rules = {}
        numeric, categorical = column_types(train)
        kinds = dict.fromkeys(numeric, "numeric") | dict.fromkeys(categorical, "categorical")
        for column, setting in settings.items():
            kind = kinds.get(column)
            method = setting["method"]
            if kind != setting["kind"] or method not in METHODS[kind] or method == "none":
                continue
            profile = outlier_profile(train[column], kind, setting.get("unit", "percent"),
                                      setting.get("threshold", DEFAULT_RARITY_THRESHOLD))
            self.rules[column] = (kind, method, profile)

    def transform(self, df, *, prediction=False):
        if not self.rules:
            return df
        data = df.copy()
        keep = pd.Series(True, index=df.index)
        for column, (kind, method, profile) in self.rules.items():
            if column not in df:
                continue
            series = df[column]
            if kind == "numeric":
                if profile["bounds"] is None:
                    continue
                affected = iqr_mask(series, profile["bounds"])
            else:
                affected = series.isin(profile["rare"].index)
            if not affected.any():
                continue
            if method == "remove":
                if prediction:
                    raise ValueError(f"La règle de suppression enregistrée pour « {column} » écarte cette observation.")
                keep &= ~affected
            elif kind == "numeric":
                values = series.astype(float)
                if method == "cap":
                    data[column] = values.clip(*profile["bounds"])
                else:
                    data[column] = values.mask(affected, profile["median"])
            else:
                replacement = "Other" if method == "other" else profile["mode"]
                data[column] = series.astype(object).mask(affected, replacement)
        return data.loc[keep]

    def transform_partition(self, data, labels, target, target_edges, train_classes):
        """Recalcule les étiquettes affectées par la seule règle explicite sur la cible."""
        if target in self.rules:
            target_only = self.transform(data[[target]])[target]
            labels = labels.loc[target_only.index].copy()
            changed = target_only.ne(data.loc[target_only.index, target])
            values = target_only.loc[changed]
            if not values.empty:
                kind, _, _ = self.rules[target]
                if target_edges is not None:
                    new_labels = apply_target_bins(values, target_edges)
                elif kind == "numeric":
                    new_labels = values.map(train_classes)
                    if new_labels.isna().any():
                        raise ValueError("Le traitement de la cible numérique créerait des classes absentes du Train.")
                else:
                    new_labels = values.astype(str)
                labels.loc[values.index] = new_labels

        treated = self.transform(data)
        kept_labels = labels.loc[treated.index]
        if kept_labels.nunique() < labels.nunique():
            raise ValueError("La suppression sur un attribut explicatif retirerait une classe entière de la cible.")
        return treated, kept_labels


def fit_outlier_training(split, target, settings):
    """Ajuste les règles et vérifie la compatibilité sur le seul Train."""
    treatment = OutlierTreatment(split.train, settings)
    classes = dict(zip(split.train[target], split.y_train))
    train, labels = treatment.transform_partition(split.train, split.y_train, target, split.target_edges, classes)
    if labels.nunique() < 2:
        raise ValueError("La variable cible doit conserver au moins deux classes dans le Train.")
    return treatment, train, labels


def treat_workflow_split(split, target, settings):
    treatment, train, y_train = fit_outlier_training(split, target, settings)
    classes = dict(zip(split.train[target], split.y_train))
    test, y_test = treatment.transform_partition(split.test, split.y_test, target, split.target_edges, classes)
    if test.empty:
        raise ValueError("La suppression des outliers ne laisse aucune ligne dans le Test.")
    if target in treatment.rules and not set(y_test).issubset(y_train):
        raise ValueError("Après le traitement de la cible, certaines classes du Test sont absentes du Train.")
    if len(set(y_train) | set(y_test)) > 20:
        raise ValueError("La cible a plus de 20 classes. Regroupez les modalités ou choisissez une autre colonne.")
    return treatment, WorkflowSplit(train, test, y_train, y_test, split.target_edges)
