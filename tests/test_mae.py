import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn import config_context
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression

from mae import MultiAgentEnsemble, YoudenThreshold, cv_splits


class EnsembleTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.X = pd.DataFrame({"x": rng.normal(size=80), "z": rng.normal(size=80)})
        self.y = np.tile([0, 1], 40)
        self.groups = np.repeat(np.arange(20), 4)
        self.ensemble = MultiAgentEnsemble({"one": ["x"], "two": ["z"]}, set(), local_k=5,
                                           candidates=("LR",), seed=42)

    def test_grouped_training_with_metadata_routing(self):
        for train, test in cv_splits(self.X, self.y, 42, self.groups):
            self.assertFalse(set(self.groups[train]) & set(self.groups[test]))
        models = (self.ensemble, YoudenThreshold(LogisticRegression(), seed=42))
        for model in models:
            with self.subTest(model=type(model).__name__):
                self.assertTrue(is_classifier(model))
                normal = clone(model).fit(self.X, self.y, groups=self.groups)
                with config_context(enable_metadata_routing=True):
                    routed = clone(model).fit(self.X, self.y, groups=self.groups)
                probabilities = routed.predict_proba(self.X)
                np.testing.assert_allclose(probabilities, normal.predict_proba(self.X))
                np.testing.assert_allclose(probabilities.sum(axis=1), 1)
                if isinstance(routed, MultiAgentEnsemble):
                    np.testing.assert_allclose(sum(routed.explain(self.X).values()), probabilities[:, 1])

    def test_invalid_training_parameters_and_unfitted_prediction(self):
        with self.assertRaises(NotFittedError):
            self.ensemble.predict_proba(self.X)
        with self.assertRaisesRegex(ValueError, "binary label"):
            self.ensemble.fit(self.X, self.y + 1)
        with self.assertRaisesRegex(ValueError, "local_k"):
            clone(self.ensemble).set_params(local_k=len(self.X)).fit(self.X, self.y)
        with self.assertRaisesRegex(ValueError, "Missing expert features"):
            self.ensemble.fit(self.X.drop(columns="z"), self.y)

    def test_threshold_accepts_sparse_input(self):
        sparse = csr_matrix(self.X.to_numpy())
        model = YoudenThreshold(LogisticRegression(), seed=42).fit(sparse, self.y)
        self.assertEqual(model.predict(sparse).shape, self.y.shape)


if __name__ == "__main__":
    unittest.main()
