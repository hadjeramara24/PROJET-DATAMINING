import unittest

import pandas as pd

from utils.data_processing import apply_data_ops, standardize_categories, suggest_category_groups
from utils.models import MODEL_NAMES, predict_one, train_model


class CategoryStandardizationTests(unittest.TestCase):
    def test_proposals_use_exact_variants_and_contextual_aliases(self):
        values = ["Male", "male", "MALE", "M", "Homme", "homme", "Female", "female",
                  "F", "Femme", "femme", "Unknown", "Mal", "Male-like"]
        expected = {"Male": values[:6], "Female": values[6:11]}
        self.assertEqual(suggest_category_groups(values, "gender"), expected)
        self.assertEqual(suggest_category_groups(values, "target"), expected)
        self.assertEqual(suggest_category_groups(["M", "F", "Homme"], "code"), {})
        self.assertEqual(
            suggest_category_groups(["Québec", " QUEBEC ", "Qué bec", "Quebéc City"], "city"),
            {"Québec": ["Québec", " QUEBEC "]},
        )

    def test_mapping_is_exact_and_preserves_unknowns_and_missing_values(self):
        values = pd.Series(["a", "b", "C", "A", None], dtype="category")
        mapped = standardize_categories(values, {"a": "b", "b": "C"})
        self.assertEqual(mapped.iloc[:4].tolist(), ["b", "C", "C", "A"])
        self.assertTrue(pd.isna(mapped.iloc[4]))
        self.assertEqual(values.iloc[:4].tolist(), ["a", "b", "C", "A"])

    def test_feature_and_target_maps_are_reused_in_training_test_and_prediction(self):
        variants = ["Québec", " QUÉBEC ", "quebec", "Montréal", "montreal", "Unknown"]
        targets = ["Oui", "oui", "OUI", "Non", "non", "Indécis"]
        data = pd.DataFrame({
            "city": variants * 12,
            "target": targets * 12,
            "value": [i % 12 for i in range(72)],
        })
        ops = {
            "types": {"city": "category"},
            "duplicates": False,
            "category_maps": {
                "city": {" QUÉBEC ": "Québec", "quebec": "Québec", "montreal": "Montréal"},
                "target": {"oui": "Oui", "OUI": "Oui", "non": "Non"},
            },
        }
        expected = apply_data_ops(data, ops, target="target")
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                params = {"auto_k": False} if name == "KNN" else None
                result = train_model(name, data, "target", None, {"data_ops": ops}, params)
                self.assertEqual(set(result["classes"]), {"Oui", "Non", "Indécis"})
                test_features = result["X_test_raw"]
                pd.testing.assert_series_equal(test_features["city"], expected.loc[test_features.index, "city"])
                pd.testing.assert_series_equal(result["y_test"], expected.loc[test_features.index, "target"])
                canonical = pd.DataFrame({"city": ["Québec"], "value": [2]})
                variant = canonical.assign(city=" QUÉBEC ")
                self.assertEqual(predict_one(result, canonical), predict_one(result, variant))

        ops["category_maps"]["city"][" QUÉBEC "] = "Unknown"
        self.assertEqual(result["data_ops"]["category_maps"]["city"][" QUÉBEC "], "Québec")
