import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

import experiment


class ExperimentTests(unittest.TestCase):
    def test_recompute_missing_table_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            key = "mat_early"
            old_summary = {"data": {"n": 1}, "agents": {}, "seconds": 9}
            experiment.write_summary(out / f"{key}_summary.json", old_summary)
            actual = pd.DataFrame({"model": ["example"], "ROC AUC": [0.75]})
            with patch.object(experiment, "run", return_value=(actual, actual, {}, {"n": 395})) as run:
                experiment.run_tasks(out, [key], jobs=1)
                experiment.run_tasks(out, [key], jobs=1)
            run.assert_called_once_with("mat", "early", jobs=1)
            self.assertEqual(json.loads((out / "summary.json").read_text())[key]["data"], {"n": 395})
            pd.testing.assert_frame_equal(pd.read_csv(out / f"{key}_tests.csv"), actual)

    def test_real_uci_fold(self):
        X, y, categorical = experiment.load("mat")
        X = X.drop(columns="G1")
        self.assertFalse({"G1", "G2", "G3", "absences"} & set(X.columns))
        tr, te = next(RepeatedStratifiedKFold(
            n_splits=5, n_repeats=5, random_state=experiment.SEED
        ).split(X, y))
        groups = experiment.scenario_groups("early", X.columns)
        scores, agents = experiment.run_fold(X, y, categorical, groups, tr, te)
        self.assertEqual(len(scores), 19)
        self.assertTrue(all(0 <= value <= 1 for row in scores.values() for value in row.values()))
        self.assertEqual(len(agents["experts"]), 4)
        np.testing.assert_allclose(sum(expert[-1] for expert in agents["experts"]), 1)


if __name__ == "__main__":
    unittest.main()
