import unittest

import pandas as pd

from utils.data_processing import WorkflowSplit, prepare_workflow_split
from utils.models import MODEL_NAMES, predict_one, train_model
from utils.outliers import OutlierTreatment, outlier_profile, treat_workflow_split


class OutlierTests(unittest.TestCase):
    def test_profiles_use_non_missing_training_values(self):
        profile = outlier_profile(pd.Series([*range(20), 100, None]), "numeric")
        self.assertEqual((profile["q1"], profile["q3"], profile["iqr"]), (5, 15, 10))
        self.assertEqual(profile["bounds"], (-10, 30))
        self.assertEqual((profile["count"], profile["total"]), (1, 21))

        values = pd.Series(pd.Categorical(["A"] * 8 + ["B"] * 2 + ["C", None],
                                          categories=["A", "B", "C", "Unused"]))
        percent = outlier_profile(values, "categorical", "percent", 20)
        occurrences = outlier_profile(values, "categorical", "count", 2)
        self.assertEqual(percent["rare"].to_dict(), {"B": 2, "C": 1})
        self.assertEqual(occurrences["rare"].to_dict(), {"C": 1})
        self.assertEqual(percent["total"], 11)

    def test_independent_methods_reuse_fitted_parameters_on_new_values(self):
        train = pd.DataFrame({
            "cap": [*range(20), 100], "median": [*range(20), 200],
            "other": ["A"] * 18 + ["B", "B", "rare"],
            "mode": ["A"] * 18 + ["B", "B", "rare"],
            "untouched": ["A"] * 20 + ["rare"],
        })
        rules = {
            "cap": {"kind": "numeric", "method": "cap"},
            "median": {"kind": "numeric", "method": "median"},
            "other": {"kind": "categorical", "method": "other", "unit": "count", "threshold": 2},
            "mode": {"kind": "categorical", "method": "mode", "unit": "count", "threshold": 2},
        }
        treatment = OutlierTreatment(train, rules)
        future = pd.DataFrame({
            "cap": [-100, 100], "median": [-200, 10], "other": ["rare", "new"],
            "mode": ["rare", "B"], "untouched": ["rare", "rare"],
        })
        processed = treatment.transform(future, prediction=True)
        self.assertEqual(processed.to_dict("list"), {
            "cap": [-10, 30], "median": [10, 10], "other": ["Other", "new"],
            "mode": ["A", "B"], "untouched": ["rare", "rare"],
        })
        self.assertEqual(future["cap"].tolist(), [-100, 100])

    def test_removal_filters_both_partitions_and_declines_affected_predictions(self):
        train = pd.DataFrame({"amount": [*range(20), 100], "category": ["A"] * 19 + ["rare", "A"],
                              "target": ["Y", "N"] * 10 + ["Y"]})
        test = pd.DataFrame({"amount": [200, 5, 6, 7], "category": ["A", "rare", "A", "unseen"],
                             "target": ["N", "Y", "N", "Y"]})
        rules = {"amount": {"kind": "numeric", "method": "remove"},
                 "category": {"kind": "categorical", "method": "remove"}}
        split = WorkflowSplit(train, test, train["target"], test["target"])
        treatment, treated = treat_workflow_split(split, "target", rules)
        self.assertEqual(treated.train.index.tolist(), list(range(19)))
        self.assertEqual(treated.test.index.tolist(), [2, 3])
        self.assertEqual(treated.y_test.tolist(), ["N", "Y"])
        with self.assertRaisesRegex(ValueError, "amount"):
            treatment.transform(test.iloc[[0]].drop(columns="target"), prediction=True)
        with self.assertRaisesRegex(ValueError, "category"):
            treatment.transform(test.iloc[[1]].drop(columns="target"), prediction=True)

    def test_categorical_target_requires_an_explicit_compatible_rule(self):
        labels = ["A"] * 12 + ["B"] * 6 + ["C", "D"]
        train = pd.DataFrame({"target": labels, "feature": ["common"] * 19 + ["rare"]})
        test = train.iloc[[0, 12, 18, 19]]
        split = WorkflowSplit(train, test, train["target"], test["target"])
        rules = {"target": {"kind": "categorical", "method": "other", "unit": "count", "threshold": 2}}
        _, treated = treat_workflow_split(split, "target", rules)
        self.assertEqual(set(treated.y_train), {"A", "B", "Other"})
        self.assertEqual(treated.y_test.tolist(), ["A", "B", "Other", "Other"])

        rules = {"target": {"kind": "categorical", "method": "mode", "unit": "count", "threshold": 20}}
        with self.assertRaisesRegex(ValueError, "deux classes"):
            treat_workflow_split(split, "target", rules)
        rules = {"feature": {"kind": "categorical", "method": "remove", "unit": "count", "threshold": 2}}
        with self.assertRaisesRegex(ValueError, "classe entière"):
            treat_workflow_split(split, "target", rules)

    def test_quantile_target_edges_do_not_depend_on_test_values(self):
        data = pd.DataFrame({"target": range(60), "feature": range(60)})
        split = prepare_workflow_split(data, "target", 3, {})
        changed = data.copy()
        changed.loc[split.test.index, "target"] = 1_000_000
        new_split = prepare_workflow_split(changed, "target", 3, {})
        self.assertEqual(split.target_edges.tolist(), new_split.target_edges.tolist())
        self.assertEqual(new_split.y_test.nunique(), 1)
        self.assertTrue(new_split.y_test.iloc[0].startswith("C3 "))

    def test_numeric_target_replacement_cannot_create_a_discrete_class(self):
        train = pd.DataFrame({"target": [0] * 12 + [1] * 8 + [100] * 2, "feature": range(22)})
        test = train.iloc[[0, 12, 20]]
        split = WorkflowSplit(train, test, train["target"].astype(str), test["target"].astype(str))
        rule = {"kind": "numeric", "method": "cap"}
        with self.assertRaisesRegex(ValueError, "classes absentes du Train"):
            treat_workflow_split(split, "target", {"target": rule})
        _, treated = treat_workflow_split(split, "target", {"target": {**rule, "method": "median"}})
        self.assertEqual(set(treated.y_train), {"0", "1"})
        self.assertEqual(treated.y_test.tolist(), ["0", "1", "0"])

    def test_four_models_apply_rules_without_learning_from_test(self):
        data = pd.DataFrame({"category": ["A", "B"] * 30, "amount": [i % 10 for i in range(60)],
                             "target": ["Y", "N", "N", "Y"] * 15})
        config = {"data_ops": {"duplicates": False}, "outliers_by_column": {
            "amount": {"kind": "numeric", "method": "median"},
            "category": {"kind": "categorical", "method": "other", "unit": "count", "threshold": 2},
        }}
        split = prepare_workflow_split(data, "target", None, config)
        rare_index = split.train.index[0]
        test_index = split.test.index[0]
        data.loc[rare_index, "category"] = "rare"
        data.loc[test_index, ["amount", "category"]] = [10_000, "test_only"]
        median = split.train["amount"].median()

        for name in MODEL_NAMES:
            with self.subTest(model=name):
                result = train_model(name, data, "target", None, config)
                treatment = result["outlier_treatment"]
                observation = pd.DataFrame({"amount": [10_000], "category": ["rare"]})
                self.assertEqual(treatment.rules["amount"][2]["median"], median)
                self.assertEqual(treatment.rules["category"][2]["rare"].index.tolist(), ["rare"])
                self.assertEqual(treatment.transform(result["X_test_raw"]).loc[test_index, "category"], "test_only")
                self.assertEqual(predict_one(result, observation), predict_one(
                    result, observation.assign(amount=median, category="Other")))
