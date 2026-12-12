"""Les 4 modèles : KNN, Naïve Bayes, C4.5 (implémentation dédiée) et CART."""
import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from utils.data_processing import SEED, Preprocessor, column_types, prepare_xy, split_data
from utils.metrics import compute_metrics, confusion

MODEL_NAMES = ["KNN", "Naïve Bayes", "C4.5", "CART"]
MODEL_KEYS = {"KNN": "knn_model", "Naïve Bayes": "naive_bayes_model",
              "C4.5": "c45_model", "CART": "cart_model"}
DEFAULT_PARAMS = {
    "KNN": {"auto_k": True, "k": 5},
    "Naïve Bayes": {},
    "C4.5": {"max_depth": 4, "min_leaf": 5, "prune": True, "confidence": 0.25, "mdl": True},
    "CART": {"max_depth": 4, "min_leaf": 5, "ccp_alpha": 0.0},
}
# Niveau de prétraitement reçu par chaque modèle
STAGES = {"KNN": "final", "Naïve Bayes": "final", "C4.5": "clean", "CART": "encoded"}


# ================================================================ C4.5
def entropy(counts) -> float:
    counts = np.asarray(counts, dtype=float)
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum()) + 0.0


def fmt(value) -> str:
    return f"{value:.4g}"


class C45Classifier:
    """C4.5 : ratio de gain, seuils continus, branches multiples pour les catégories,
    correction MDL des attributs continus (version 8) et élagage pessimiste
    par remplacement de sous-arbre (sans « subtree raising »).
    Les valeurs manquantes doivent être traitées avant (prétraitement)."""

    def __init__(self, max_depth=4, min_leaf=5, prune=True, confidence=0.25, mdl=True):
        self.max_depth, self.min_leaf = max_depth, min_leaf
        self.prune, self.confidence, self.mdl = prune, confidence, mdl

    def fit(self, X: pd.DataFrame, y):
        self.features = list(X.columns)
        self.numeric = set(column_types(X)[0])
        y = np.asarray(y)
        self.classes_, codes = np.unique(y, return_inverse=True)
        data = {c: X[c].to_numpy(dtype=float if c in self.numeric else object) for c in self.features}
        self.root = self._build(data, codes, np.arange(len(codes)), self.features, 0)
        if self.prune:
            self._prune(self.root)
        return self

    # ---- évaluation des attributs
    def _numeric_split(self, values, codes):
        order = np.argsort(values, kind="stable")
        values, codes = values[order], codes[order]
        n, k = len(codes), len(self.classes_)
        cuts = np.where(values[:-1] < values[1:])[0]       # coupure après la position i
        n_distinct = len(cuts) + 1
        cuts = cuts[(cuts + 1 >= self.min_leaf) & (n - cuts - 1 >= self.min_leaf)]
        if len(cuts) == 0:
            return None
        cumulated = np.cumsum(np.eye(k)[codes], axis=0)
        left = cumulated[cuts]
        right = cumulated[-1] - left
        n_left = left.sum(axis=1)

        def h(matrix):
            p = matrix / matrix.sum(axis=1, keepdims=True)
            return -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=1)

        gains = entropy(cumulated[-1]) - (n_left * h(left) + (n - n_left) * h(right)) / n
        best = int(np.argmax(gains))
        raw_gain = float(gains[best])
        penalty = np.log2(n_distinct - 1) / n if self.mdl and n_distinct > 2 else 0.0
        i = cuts[best]
        threshold = float((values[i] + values[i + 1]) / 2)
        return {"threshold": threshold, "raw_gain": raw_gain, "penalty": float(penalty),
                "gain": raw_gain - float(penalty),
                "split_info": entropy([n_left[best], n - n_left[best]])}

    def _categorical_split(self, values, codes):
        k = len(self.classes_)
        _, groups = np.unique(values.astype(str), return_inverse=True)
        sizes = np.bincount(groups)
        if len(sizes) < 2 or (sizes >= self.min_leaf).sum() < 2:
            return None
        remainder = sum(sizes[g] / len(codes) * entropy(np.bincount(codes[groups == g], minlength=k))
                        for g in range(len(sizes)))
        gain = entropy(np.bincount(codes, minlength=k)) - remainder
        return {"threshold": None, "raw_gain": float(gain), "penalty": 0.0,
                "gain": float(gain), "split_info": entropy(sizes)}

    def evaluate(self, data, codes, rows, features):
        """Renvoie (candidats, meilleur) pour les lignes `rows`."""
        candidates = []
        for name in features:
            splitter = self._numeric_split if name in self.numeric else self._categorical_split
            info = splitter(data[name][rows], codes[rows])
            if info and info["gain"] > 1e-12 and info["split_info"] > 1e-12:
                info.update(attribute=name, gain_ratio=info["gain"] / info["split_info"])
                candidates.append(info)
        if not candidates:
            return [], None
        mean_gain = np.mean([c["gain"] for c in candidates])
        for c in candidates:
            c["eligible"] = bool(c["gain"] >= mean_gain - 1e-12)
            c["mean_gain"] = float(mean_gain)
        best = max((c for c in candidates if c["eligible"]), key=lambda c: c["gain_ratio"])
        candidates.sort(key=lambda c: c["gain_ratio"], reverse=True)
        return candidates, best

    # ---- construction
    def _build(self, data, codes, rows, features, depth):
        counts = np.bincount(codes[rows], minlength=len(self.classes_))
        node = {"counts": counts, "n": len(rows), "entropy": entropy(counts),
                "prediction": self.classes_[int(np.argmax(counts))], "children": [],
                "split": None, "candidates": []}
        if node["entropy"] == 0 or depth >= self.max_depth or len(rows) < 2 * self.min_leaf:
            return node
        candidates, best = self.evaluate(data, codes, rows, features)
        if best is None:
            return node
        node["split"], node["candidates"] = best, candidates
        name = best["attribute"]
        values = data[name][rows]
        if name in self.numeric:
            low = values <= best["threshold"]
            parts = [(f"≤ {fmt(best['threshold'])}", None, rows[low]),
                     (f"> {fmt(best['threshold'])}", None, rows[~low])]
            remaining = features
        else:
            text = values.astype(str)
            parts = [(f"= {v}", v, rows[text == v]) for v in np.unique(text)]
            remaining = [f for f in features if f != name]
        for label, category, subset in parts:
            child = self._build(data, codes, subset, remaining, depth + 1)
            node["children"].append({"label": label, "category": category, "node": child})
        return node

    # ---- élagage pessimiste
    def _pessimistic_errors(self, node):
        n, errors = node["n"], node["n"] - int(node["counts"].max())
        upper = 1.0 if errors >= n else beta.ppf(1 - self.confidence, errors + 1, n - errors)
        return n * float(upper)

    def _prune(self, node):
        if not node["children"]:
            return self._pessimistic_errors(node)
        subtree = sum(self._prune(child["node"]) for child in node["children"])
        as_leaf = self._pessimistic_errors(node)
        if as_leaf <= subtree + 0.1:
            node["children"], node["split"], node["candidates"] = [], None, []
            return as_leaf
        return subtree

    # ---- prédiction
    def _leaf(self, row):
        node = self.root
        path = []
        while node["children"]:
            split = node["split"]
            value = row[split["attribute"]]
            if split["attribute"] in self.numeric:
                child = node["children"][0 if value <= split["threshold"] else 1]
            else:
                child = next((c for c in node["children"] if c["category"] == str(value)), None)
                if child is None:           # catégorie jamais vue : on s'arrête ici
                    break
            path.append(f"{split['attribute']} {child['label']}")
            node = child["node"]
        return node, path

    def predict_proba(self, X):
        leaves = [self._leaf(row)[0] for row in X.to_dict("records")]
        return np.array([leaf["counts"] / leaf["counts"].sum() for leaf in leaves])

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def decision_path(self, X):
        return self._leaf(X.to_dict("records")[0])[1]

    def internal_nodes(self):
        stack, found = [(self.root, 0, "Racine")], []
        while stack:
            node, depth, where = stack.pop(0)
            if node["children"]:
                found.append((node, depth, where))
                for child in node["children"]:
                    condition = f"{node['split']['attribute']} {child['label']}"
                    path = condition if where == "Racine" else f"{where} ET {condition}"
                    stack.append((child["node"], depth + 1, path))
        return found


# ================================================================ arbres (format DOT)
def _quote(text) -> str:
    return str(text).replace("\\", "\\\\").replace('"', '\\"')


def _dot(lines):
    head = ['digraph T {', 'bgcolor="transparent"; ranksep=0.55;',
            'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, '
            'color="#00000000", fontcolor="#17131F"];',
            'edge [color="#8F86B5", fontcolor="#F4F1EA", fontname="Helvetica", fontsize=11];']
    return "\n".join(head + lines + ["}"])


def _node_line(i, parts, color):
    label = "\\n".join(_quote(p) for p in parts)
    return f'n{i} [label="{label}", fillcolor="{color}"];'


def c45_to_dot(model: C45Classifier) -> str:
    lines, counter = [], [0]

    def walk(node):
        i = counter[0]
        counter[0] += 1
        if node["children"]:
            s = node["split"]
            title = s["attribute"] + (f" ≤ {fmt(s['threshold'])} ?" if s["threshold"] is not None else " ?")
            parts = [title, f"Entropy = {node['entropy']:.4f}", f"Information Gain = {s['gain']:.4f}",
                     f"Split Info = {s['split_info']:.4f}", f"Gain Ratio = {s['gain_ratio']:.4f}",
                     f"n = {node['n']}"]
            lines.append(_node_line(i, parts, "#BBA7F5"))
        else:
            parts = [f"Classe : {node['prediction']}", f"Entropy = {node['entropy']:.4f}",
                     f"n = {node['n']}"]
            lines.append(_node_line(i, parts, "#F4DD8F"))
        for child in node["children"]:
            j = walk(child["node"])
            text = child["label"]
            if node["split"]["threshold"] is not None:
                text = "Oui" if text.startswith("≤") else "Non"
            lines.append(f'n{i} -> n{j} [label="{_quote(text)}"];')
        return i

    walk(model.root)
    return _dot(lines)


# ================================================================ CART
def gini(counts) -> float:
    p = np.asarray(counts, dtype=float) / np.sum(counts)
    return float(1 - (p ** 2).sum())


def cart_nodes(model, features) -> list:
    """Pour chaque séparation : Gini du parent, des enfants et Δ Gini."""
    t = model.tree_
    rows, queue = [], [(0, 0)]
    while queue:
        i, depth = queue.pop(0)
        left, right = t.children_left[i], t.children_right[i]
        if left == -1:
            continue
        n, nl, nr = t.n_node_samples[i], t.n_node_samples[left], t.n_node_samples[right]
        delta = t.impurity[i] - nl / n * t.impurity[left] - nr / n * t.impurity[right]
        rows.append({"Nœud": int(i), "Profondeur": depth, "Attribut": features[t.feature[i]],
                     "Seuil": float(t.threshold[i]), "n": int(n), "Gini parent": float(t.impurity[i]),
                     "n gauche": int(nl), "Gini gauche": float(t.impurity[left]),
                     "n droite": int(nr), "Gini droite": float(t.impurity[right]),
                     "Δ Gini": float(delta)})
        queue += [(left, depth + 1), (right, depth + 1)]
    return rows


def cart_root_candidates(X, y, min_leaf) -> pd.DataFrame:
    """Meilleur seuil de CHAQUE attribut à la racine : montre pourquoi CART choisit le premier."""
    classes, codes = np.unique(np.asarray(y), return_inverse=True)
    n = len(codes)
    onehot = np.eye(len(classes))[codes]
    parent = gini(onehot.sum(axis=0))
    rows = []
    for name in X.columns:
        values = X[name].to_numpy(dtype=float)
        order = np.argsort(values, kind="stable")
        values = values[order]
        cumulated = np.cumsum(onehot[order], axis=0)
        cuts = np.where(values[:-1] < values[1:])[0]
        cuts = cuts[(cuts + 1 >= min_leaf) & (n - cuts - 1 >= min_leaf)]
        if len(cuts) == 0:
            continue
        left = cumulated[cuts]
        right = cumulated[-1] - left
        nl = left.sum(axis=1)
        gl = 1 - ((left / nl[:, None]) ** 2).sum(axis=1)
        gr = 1 - ((right / (n - nl)[:, None]) ** 2).sum(axis=1)
        deltas = parent - (nl * gl + (n - nl) * gr) / n
        b = int(np.argmax(deltas))
        rows.append({"Attribut": name, "Meilleur seuil": (values[cuts[b]] + values[cuts[b] + 1]) / 2,
                     "Gini gauche": gl[b], "Gini droite": gr[b], "Δ Gini": deltas[b]})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Δ Gini", ascending=False).reset_index(drop=True)


def cart_to_dot(model, features) -> str:
    t = model.tree_
    splits = {r["Nœud"]: r for r in cart_nodes(model, features)}
    lines = []
    for i in range(t.node_count):
        if i in splits:
            r = splits[i]
            parts = [f"{r['Attribut']} ≤ {fmt(r['Seuil'])} ?", f"Gini Index = {r['Gini parent']:.4f}",
                     f"Δ Gini = {r['Δ Gini']:.4f}", f"n = {r['n']}"]
            lines.append(_node_line(i, parts, "#BBA7F5"))
            lines.append(f'n{i} -> n{t.children_left[i]} [label="Oui"];')
            lines.append(f'n{i} -> n{t.children_right[i]} [label="Non"];')
        else:
            winner = model.classes_[int(np.argmax(t.value[i][0]))]
            parts = [f"Classe : {winner}", f"Gini Index = {t.impurity[i]:.4f}",
                     f"n = {t.n_node_samples[i]}"]
            lines.append(_node_line(i, parts, "#F4DD8F"))
    return _dot(lines)


def cart_path(model, X, features) -> list:
    t, path, i = model.tree_, [], 0
    while t.children_left[i] != -1:
        name = features[t.feature[i]]
        low = np.float32(X.iloc[0][name]) <= t.threshold[i]
        path.append(f"{name} {'≤' if low else '>'} {fmt(t.threshold[i])}")
        i = t.children_left[i] if low else t.children_right[i]
    return path


# ================================================================ KNN : meilleur K
def search_best_k(X_raw, y, config, k_max=15) -> pd.DataFrame:
    """Accuracy de K = 1..15 par validation croisée sur l'ENTRAÎNEMENT uniquement.
    Le prétraitement est réajusté dans chaque pli (pas de fuite de données)."""
    smallest = y.value_counts().min()
    if smallest >= 2:
        splitter = StratifiedKFold(min(5, smallest), shuffle=True, random_state=SEED)
    else:
        splitter = KFold(5, shuffle=True, random_state=SEED)
    folds = []
    for train_idx, valid_idx in splitter.split(X_raw, y):
        prep = Preprocessor(**config)
        train, y_train = prep.fit_transform(X_raw.iloc[train_idx], y.iloc[train_idx])
        valid = prep.transform(X_raw.iloc[valid_idx])
        folds.append((train["final"], y_train, valid["final"], y.iloc[valid_idx]))
    limit = min(k_max, min(len(f[0]) for f in folds))
    rows = []
    for k in range(1, limit + 1):
        scores = [KNeighborsClassifier(n_neighbors=k).fit(a, b).score(c, d) for a, b, c, d in folds]
        rows.append({"K": k, "Accuracy": float(np.mean(scores))})
    return pd.DataFrame(rows)


# ================================================================ entraînement commun
def train_model(name, df, target, bins, config, params=None) -> dict:
    """Découpe 70/30, ajuste le prétraitement sur les 70 %, entraîne et évalue."""
    params = {**DEFAULT_PARAMS[name], **(params or {})}
    data = df.copy()
    prep_ops = config.get("data_ops", {})
    for col, dtype in prep_ops.get("types", {}).items():
        if col in data.columns and col != target:
            if dtype == "int": data[col] = pd.to_numeric(data[col], errors="coerce").round().astype("Int64")
            elif dtype == "float": data[col] = pd.to_numeric(data[col], errors="coerce")
            elif dtype == "string": data[col] = data[col].astype("string")
            elif dtype == "category": data[col] = data[col].astype("category")
    drop_cols = [c for c in prep_ops.get("drop", []) if c in data.columns and c != target]
    if drop_cols: data = data.drop(columns=drop_cols)
    if prep_ops.get("duplicates", True): data = data.drop_duplicates()
    for col, mapping in prep_ops.get("category_maps", {}).items():
        if col in data.columns: data[col] = data[col].replace(mapping)
    X, y = prepare_xy(data, target, bins, drop_missing=False)
    test_size = config.get("test_size", 0.30)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size)
    prep_config = {k: v for k, v in config.items() if k not in ("test_size", "data_ops", "missing_by_column")}
    # Suppression des observations incomplètes par attribut, séparément dans chaque partition.
    missing_methods = config.get("missing_by_column", {})
    for col, method in missing_methods.items():
        if method == "Supprimer les lignes" and col in X_train.columns:
            keep_train = X_train[col].notna()
            X_train, y_train = X_train.loc[keep_train], y_train.loc[keep_train]
            keep_test = X_test[col].notna()
            X_test, y_test = X_test.loc[keep_test], y_test.loc[keep_test]
    if len(X_train) < 2 or len(X_test) < 1:
        raise ValueError("La suppression des valeurs manquantes laisse trop peu de lignes dans train ou test.")
    prep = Preprocessor(**prep_config)
    prep.missing_by_column = {c: m for c, m in missing_methods.items() if m != "Supprimer les lignes"}
    train, y_fit = prep.fit_transform(X_train, y_train)
    if y_fit.nunique() < 2:
        raise ValueError("Le jeu d'entraînement ne contient qu'une seule classe.")
    test = prep.transform(X_test)
    stage = STAGES[name]
    A, B = train[stage], test[stage]
    extras = {}

    if name == "KNN":
        k = int(params["k"])
        if params["auto_k"]:
            scores = search_best_k(X_train, y_train, prep_config)
            best = scores.loc[scores["Accuracy"].idxmax()]   # ex æquo : le plus petit K
            k = int(best["K"])
            extras.update(k_scores=scores, best_cv_accuracy=float(best["Accuracy"]))
        k = min(k, len(A))
        extras["k"] = k
        model = KNeighborsClassifier(n_neighbors=k).fit(A, y_fit)
    elif name == "Naïve Bayes":
        model = GaussianNB().fit(A, y_fit)
        numeric = X_train.select_dtypes(include="number")
        extras["correlation"] = numeric.corr(numeric_only=True)
    elif name == "C4.5":
        model = C45Classifier(**params).fit(A, y_fit)
    elif name == "CART":
        model = DecisionTreeClassifier(criterion="gini", max_depth=params["max_depth"],
                                       min_samples_leaf=params["min_leaf"],
                                       ccp_alpha=params["ccp_alpha"], random_state=SEED).fit(A, y_fit)
        extras["root_candidates"] = cart_root_candidates(A, y_fit, params["min_leaf"])
    else:
        raise ValueError("Modèle inconnu.")

    predictions = model.predict(B)
    classes = list(model.classes_)
    return {
        "name": name, "model": model, "preprocessor": prep, "stage": stage, "params": params,
        "features": list(A.columns), "classes": classes, "y_test": y_test,
        "y_pred": pd.Series(predictions, index=y_test.index), "proba": model.predict_proba(B),
        "metrics": compute_metrics(y_test, predictions),
        "confusion": confusion(y_test, predictions, sorted(set(y) )),
        "labels": sorted(set(y)), "X_test_raw": X_test, "extras": extras,
        "split": (train["final"], test["final"], y_fit, y_test),
        "test_size": test_size, "data_ops": prep_ops,
    }


def predict_one(result, observation: pd.DataFrame):
    """Prédit une observation brute avec les mêmes opérations déterministes et le prétraitement appris."""
    observation = observation.copy()
    ops = result.get("data_ops", {})
    for col, dtype in ops.get("types", {}).items():
        if col in observation.columns:
            if dtype == "int": observation[col] = pd.to_numeric(observation[col], errors="coerce").round().astype("Int64")
            elif dtype == "float": observation[col] = pd.to_numeric(observation[col], errors="coerce")
            elif dtype == "string": observation[col] = observation[col].astype("string")
            elif dtype == "category": observation[col] = observation[col].astype("category")
    for col, mapping in ops.get("category_maps", {}).items():
        if col in observation.columns: observation[col] = observation[col].replace(mapping)
    observation = observation[result["preprocessor"].columns]
    data = result["preprocessor"].transform(observation)[result["stage"]]
    proba = result["model"].predict_proba(data)[0]
    path = []
    if result["name"] == "C4.5":
        path = result["model"].decision_path(data)
    elif result["name"] == "CART":
        path = cart_path(result["model"], data, result["features"])
    return result["classes"][int(np.argmax(proba))], dict(zip(result["classes"], proba)), path
