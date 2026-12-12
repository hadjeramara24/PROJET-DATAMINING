"""Chargement, analyse et prétraitement des données (sans dépendance à Streamlit)."""
import io
import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

TEST_SIZE = 0.30
SEED = 42


# ---------------------------------------------------------------- chargement
def load_dataset(content: bytes, filename: str, sep=None) -> pd.DataFrame:
    """Lit un fichier CSV, Excel ou ARFF. sep=None : détection automatique."""
    ext = filename.lower().rsplit(".", 1)[-1]
    if ext == "csv":
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = content.decode("latin-1")
        df = pd.read_csv(io.StringIO(text), sep=sep, engine="python")
    elif ext in ("xlsx", "xlsm"):
        df = pd.read_excel(io.BytesIO(content), engine="openpyxl")
    elif ext == "arff":
        # Limite de SciPy : les attributs de type "string" ne sont pas pris en charge.
        data, _ = arff.loadarff(io.StringIO(content.decode("utf-8", errors="replace")))
        df = pd.DataFrame(data)
        for col in df.columns:
            df[col] = df[col].map(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
    else:
        raise ValueError("Format non pris en charge. Utilisez CSV, XLSX ou ARFF.")

    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError("Deux colonnes portent le même nom.")
    df = df.replace(r"^\s*\??\s*$", np.nan, regex=True).replace([np.inf, -np.inf], np.nan)
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all").reset_index(drop=True)
    # Une colonne devenue entièrement numérique après remplacement des "?" est reconvertie.
    for col in df.columns:
        if not is_numeric_dtype(df[col]):
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().sum() == df[col].notna().sum():
                df[col] = converted
    if df.empty or df.shape[1] < 2:
        raise ValueError("Le fichier doit contenir au moins 2 colonnes et 1 ligne. Vérifiez le séparateur.")
    return df


def column_types(df: pd.DataFrame):
    numeric = [c for c in df.columns if is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])]
    categorical = [c for c in df.columns if c not in numeric]
    return numeric, categorical


# ---------------------------------------------------------------- standardisation catégorielle
GENDER_ALIASES = {
    "male": "Male", "m": "Male", "homme": "Male", "masculin": "Male",
    "female": "Female", "f": "Female", "femme": "Female", "feminin": "Female",
}


def _category_key(value: str) -> str:
    """Ignore la casse, les espaces superflus et les accents des lettres latines."""
    decomposed = unicodedata.normalize("NFD", " ".join(value.lower().split()))
    letters = []
    latin = False
    for char in decomposed:
        if not unicodedata.combining(char):
            latin = unicodedata.name(char, "").startswith("LATIN ")
        elif latin:
            continue
        letters.append(char)
    return unicodedata.normalize("NFC", "".join(letters))


def suggest_category_groups(values, column: str) -> dict:
    """Propose des groupes de valeurs distinctes, classées de la plus fréquente à la moins fréquente."""
    keys = {value: _category_key(value) for value in values if isinstance(value, str)}
    gender_labels = {GENDER_ALIASES[key] for key in keys.values() if len(key) > 1 and key in GENDER_ALIASES}
    gender_column = _category_key(column) in {"gender", "sex", "sexe"} or len(gender_labels) == 2
    aliases = GENDER_ALIASES if gender_column else {}
    groups = {}
    for value, key in keys.items():
        if key:
            canonical = aliases.get(key)
            groups.setdefault((canonical or key, canonical), []).append(value)

    return {
        canonical or " ".join(variants[0].split()): variants
        for (_, canonical), variants in groups.items()
        if len(variants) > 1 or (canonical is not None and variants[0] != canonical)
    }


def standardize_categories(series: pd.Series, mapping: dict) -> pd.Series:
    """Applique une seule fois les correspondances exactes et préserve les valeurs manquantes."""
    if not mapping:
        return series
    standardized = series.astype(object)
    matched = standardized.notna() & standardized.isin(mapping)
    standardized.loc[matched] = standardized.loc[matched].map(mapping)
    return standardized


def convert_column_type(series: pd.Series, dtype: str | None) -> pd.Series:
    if dtype == "int":
        return pd.to_numeric(series, errors="coerce").round().astype("Int64")
    if dtype == "float":
        return pd.to_numeric(series, errors="coerce")
    if dtype in ("string", "category"):
        return series.astype(dtype)
    return series


def apply_data_ops(df, ops, *, target=None, categorical=None):
    """Applique les opérations déterministes du workflow, avant le fit ou en prédiction."""
    data = df.copy()
    for col, dtype in ops.get("types", {}).items():
        if col in data.columns and col != target:
            data[col] = convert_column_type(data[col], dtype)
    if target is not None:
        drops = [c for c in ops.get("drop", []) if c in data.columns and c != target]
        if drops:
            data = data.drop(columns=drops)
        if ops.get("duplicates", True):
            data = data.drop_duplicates()
    if categorical is None:
        _, categorical = column_types(data)
    for col, mapping in ops.get("category_maps", {}).items():
        if col in data.columns and col in categorical and mapping:
            data[col] = standardize_categories(data[col], mapping)
    return data


# ---------------------------------------------------------------- variable cible
def make_target(series: pd.Series, bins=None) -> pd.Series:
    """Transforme la cible en classes (texte). `bins` découpe une cible numérique par quantiles."""
    if bins:
        if not is_numeric_dtype(series):
            raise ValueError("Seule une cible numérique peut être découpée en classes.")
        codes, edges = pd.qcut(series, q=bins, labels=False, retbins=True, duplicates="drop")
        names = [f"C{i + 1} [{edges[i]:.10g} ; {edges[i + 1]:.10g}]" for i in range(len(edges) - 1)]
        return codes.map(lambda i: names[int(i)])
    if is_numeric_dtype(series) and np.all(np.mod(series.astype(float), 1) == 0):
        series = series.astype("int64")
    return series.astype(str)


def prepare_xy(df: pd.DataFrame, target: str, bins=None, drop_missing=False):
    data = df.dropna(subset=[target])
    if drop_missing:
        data = data.dropna()
    if len(data) < 10:
        raise ValueError("Moins de 10 lignes exploitables. Choisissez une autre méthode pour les valeurs manquantes.")
    y = make_target(data[target], bins)
    if y.nunique() < 2:
        raise ValueError("La variable cible doit contenir au moins 2 classes.")
    if y.nunique() > 20:
        raise ValueError("La cible a plus de 20 classes. Découpez-la en classes ou choisissez une autre colonne.")
    return data.drop(columns=[target]), y


def split_data(X, y, test_size=TEST_SIZE, *, stratify=True):
    """Découpage train/test configurable, stratifié quand c'est possible."""
    test_size = float(test_size)
    if not 0.10 <= test_size <= 0.30:
        raise ValueError("La proportion du test doit être comprise entre 10 % et 30 %.")
    n_test = int(np.ceil(len(y) * test_size))
    can_stratify = (stratify and y.value_counts().min() >= 2 and n_test >= y.nunique()
                    and len(y) - n_test >= y.nunique())
    return train_test_split(X, y, test_size=test_size, random_state=SEED,
                            stratify=y if can_stratify else None)


@dataclass
class WorkflowSplit:
    train: pd.DataFrame
    test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    target_edges: np.ndarray | None = None


def apply_target_bins(series, edges):
    names = [f"C{i + 1} [{edges[i]:.10g} ; {edges[i + 1]:.10g}]" for i in range(len(edges) - 1)]
    # Les observations hors de l'étendue du train rejoignent la classe extrême.
    limits = np.r_[-np.inf, edges[1:-1], np.inf]
    return pd.cut(series, limits, labels=names).astype(str)


def prepare_workflow_split(df, target, bins, config):
    """Partage le découpage et le filtrage des valeurs manquantes entre aperçu et entraînement."""
    data = apply_data_ops(df, config.get("data_ops", {}), target=target).dropna(subset=[target])
    if len(data) < 10:
        raise ValueError("Moins de 10 lignes exploitables. Choisissez une autre méthode pour les valeurs manquantes.")
    if not data.index.is_unique:
        data = data.reset_index(drop=True)
    labels = data[target] if bins else make_target(data[target])
    train, test, y_train, y_test = split_data(data, labels, config.get("test_size", TEST_SIZE),
                                             stratify=not bins)
    missing = [col for col, method in config.get("missing_by_column", {}).items()
               if method == "Supprimer les lignes" and col in data.columns and col != target]
    if missing:
        train, test = train.dropna(subset=missing), test.dropna(subset=missing)
        y_train, y_test = y_train.loc[train.index], y_test.loc[test.index]
    if len(train) < 2 or test.empty:
        raise ValueError("La suppression des valeurs manquantes laisse trop peu de lignes dans train ou test.")
    edges = None
    if bins:
        _, edges = pd.qcut(train[target], q=bins, labels=False, retbins=True, duplicates="drop")
        if len(edges) < 3:
            raise ValueError("La cible numérique doit former au moins deux classes dans le Train.")
        y_train, y_test = apply_target_bins(train[target], edges), apply_target_bins(test[target], edges)
    return WorkflowSplit(train, test, y_train, y_test, edges)


# ---------------------------------------------------------------- outliers
def iqr_statistics(values):
    q1, median, q3 = values.quantile([0.25, 0.50, 0.75])
    iqr = q3 - q1
    return {"q1": q1, "q3": q3, "iqr": iqr, "median": median,
            "bounds": (q1 - 1.5 * iqr, q3 + 1.5 * iqr)}


def iqr_mask(series, bounds):
    low, high = bounds
    return ((series < low) | (series > high)).fillna(False)


def iqr_bounds(df: pd.DataFrame) -> dict:
    """Bornes IQR des colonnes numériques (les colonnes binaires ou à IQR nul sont ignorées)."""
    bounds = {}
    for col in column_types(df)[0]:
        values = df[col].dropna()
        if values.nunique() <= 2:
            continue
        stats = iqr_statistics(values)
        if stats["iqr"] > 0:
            bounds[col] = stats["bounds"]
    return bounds


def outlier_mask(df: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    mask = pd.DataFrame(False, index=df.index, columns=list(bounds))
    for col, limits in bounds.items():
        mask[col] = iqr_mask(df[col], limits)
    return mask


# ---------------------------------------------------------------- pipeline
def make_preprocessor(config):
    options = {key: config[key] for key in ("missing", "encoding", "scaler", "outliers") if key in config}
    prep = Preprocessor(**options)
    prep.missing_by_column = {col: method for col, method in config.get("missing_by_column", {}).items()
                              if method != "Supprimer les lignes"}
    return prep


class Preprocessor:
    """Apprend les paramètres sur l'entraînement (fit) puis les réapplique (transform).

    Trois niveaux de sortie :
      clean   : valeurs imputées et outliers plafonnés, catégories en texte (C4.5)
      encoded : clean + encodage numérique (CART)
      final   : encoded + mise à l'échelle (KNN, Naïve Bayes)
    """

    def __init__(self, missing="Médiane", encoding="onehot", scaler="standard", outliers="none"):
        self.missing, self.encoding, self.scaler_name, self.outliers = missing, encoding, scaler, outliers
        self.missing_by_column = {}

    def _impute(self, X):
        X = X[self.columns].copy()
        for col in self.columns:
            if col in self.numeric:
                X[col] = pd.to_numeric(X[col], errors="coerce").fillna(self.fill[col]).astype(float)
            else:
                X[col] = X[col].astype(object).where(X[col].notna(), self.fill[col]).astype(str)
        return X

    def _cap(self, X):
        for col, (low, high) in self.bounds.items():
            X[col] = X[col].clip(low, high)
        return X

    def fit_transform(self, X, y):
        """Ajuste sur X et renvoie (sorties, y). La suppression d'outliers ne touche que ces lignes."""
        self.columns = list(X.columns)
        self.numeric, self.categorical = column_types(X)
        self.fill = {}
        for col in self.columns:
            values = X[col].dropna()
            if values.empty:
                self.fill[col] = 0.0 if col in self.numeric else "inconnu"
            elif self.missing == "Mode" or col in self.categorical:
                self.fill[col] = values.mode().iloc[0]
            else:
                method = self.missing_by_column.get(col, self.missing)
                if method == "Moyenne" and col in self.numeric:
                    self.fill[col] = values.mean()
                elif method == "Mode":
                    self.fill[col] = values.mode().iloc[0]
                elif col in self.numeric:
                    self.fill[col] = values.median()
                else:
                    self.fill[col] = values.mode().iloc[0]
        clean = self._impute(X)
        self.bounds = iqr_bounds(clean) if self.outliers != "none" else {}
        self.n_outlier_values = int(outlier_mask(clean, self.bounds).sum().sum())
        self.n_removed = 0
        if self.outliers == "remove":
            keep = ~outlier_mask(clean, self.bounds).any(axis=1)
            self.n_removed = int((~keep).sum())
            clean, y = clean[keep], y[keep]
            if len(clean) < 10 or y.nunique() < 2:
                raise ValueError("La suppression des outliers retire trop de lignes. Choisissez « Traiter ».")
        elif self.outliers == "cap":
            clean = self._cap(clean)

        self.encoder = None
        if self.categorical:
            if self.encoding == "onehot":
                self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            else:  # équivalent de LabelEncoder, appliqué à plusieurs colonnes explicatives
                self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            self.encoder.fit(clean[self.categorical])
        encoded = self._encode(clean)

        self.scaler = None
        self.scaled_columns = list(self.numeric)
        if self.encoding == "label":
            self.scaled_columns += self.categorical
        if self.scaler_name and self.scaled_columns:
            self.scaler = StandardScaler() if self.scaler_name == "standard" else MinMaxScaler()
            self.scaler.fit(encoded[self.scaled_columns])
        return {"clean": clean, "encoded": encoded, "final": self._scale(encoded)}, y

    def _encode(self, clean):
        if self.encoder is None:
            return clean[self.numeric].copy()
        values = self.encoder.transform(clean[self.categorical])
        if self.encoding == "onehot":
            names = self.encoder.get_feature_names_out(self.categorical)
        else:
            names = self.categorical
        coded = pd.DataFrame(values, columns=names, index=clean.index)
        if self.encoding == "label":
            return pd.concat([clean[self.numeric], coded], axis=1)[self.columns]
        return pd.concat([clean[self.numeric], coded], axis=1)

    def _scale(self, encoded):
        final = encoded.copy()
        if self.scaler is not None:
            final[self.scaled_columns] = self.scaler.transform(encoded[self.scaled_columns])
        return final

    def transform(self, X):
        """Applique les paramètres appris à de nouvelles données. Aucune ligne n'est supprimée."""
        clean = self._impute(X)
        if self.outliers == "cap":
            clean = self._cap(clean)
        encoded = self._encode(clean)
        return {"clean": clean, "encoded": encoded, "final": self._scale(encoded)}
