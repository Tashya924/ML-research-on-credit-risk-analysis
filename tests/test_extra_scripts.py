"""Split-isolation guarantees of the leak-audit and balance-control scripts."""

import importlib.util
import unittest
from pathlib import Path

import pandas as pd

from creditrisk.data import CAT, TARGET, feature_groups, load_dataset, partitions

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row_hashes(x):
    return set(pd.util.hash_pandas_object(x, index=False))


class IsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = load_dataset().frame

    def test_leak_audit_honest_training_has_no_validation_or_test_rows(self):
        s = load("leak_audit").honest_split(self.frame, 101)
        groups = feature_groups(self.frame)
        train = s["train_rows"]
        self.assertTrue(set(train) <= set(s["base_train"]))
        self.assertFalse(set(train) & set(s["validation_rows"]))
        self.assertFalse(set(train) & set(s["test_rows"]))
        self.assertFalse(set(groups[train]) & set(groups[s["validation_rows"]]))
        self.assertFalse(set(groups[train]) & set(groups[s["test_rows"]]))
        self.assertAlmostEqual(s["ytr"].mean(), 0.5, places=3)

    def test_balance_control_oversampling_uses_only_training_rows(self):
        bal = load("balance_control")
        (train, validation, test), _ = partitions(self.frame, 101)
        held = row_hashes(pd.concat([validation, test]).drop(columns=TARGET))
        ros_x, ros_y = bal.balanced_training_rows(train, "ros", 101)
        self.assertFalse(row_hashes(ros_x) & held)
        self.assertAlmostEqual(ros_y.mean(), 0.5, places=3)
        small = train.iloc[:5000]
        sm_x, sm_y = bal.balanced_training_rows(small, "smotenc", 101)
        self.assertAlmostEqual(sm_y.mean(), 0.5, places=2)
        for c in CAT:  # synthetic categories come from training values only
            self.assertTrue(set(sm_x[c]) <= set(small[c]))


if __name__ == "__main__":
    unittest.main()
