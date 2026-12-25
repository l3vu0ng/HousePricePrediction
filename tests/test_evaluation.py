"""Kiểm thử đơn vị cho mô-đun đánh giá tập test 440 mẫu (Tuần 3 · Buổi 3.1)."""

from __future__ import annotations

import ast
import csv
import io
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import data_prep  # noqa: E402
import evaluation  # noqa: E402


RAW_CSV_PATH = ROOT / "docs" / "evidence" / "week1" / "AmesHousing.csv"
SCHEMA_PATH = ROOT / "src" / "feature_schema.json"
NB06_PATH = ROOT / "notebooks" / "06_week3_test_evaluation.ipynb"


class TestWeek3TestEvaluation(unittest.TestCase):
    def test_evaluate_test_set_and_csv_verification(self) -> None:
        pids = ["P001", "P002", "P003", "P004"]
        features = [
            [1200, 7000, 5, 1965, 1, 1],
            [1800, 9500, 7, 2002, 2, 2],
            [2600, 12000, 9, 2008, 3, 3],
            [900, 5000, 4, 1950, 1, 0],
        ]
        y_true = [130000.0, 210000.0, 380000.0, 95000.0]
        y_xgb = [135000.0, 205000.0, 340000.0, 98000.0]

        result = evaluation.evaluate_test_set(
            pids=pids,
            feature_rows=features,
            actual_prices=y_true,
            xgb_predictions=y_xgb,
            baseline_prediction_usd=180006.30,
            top_k_errors=2,
        )

        self.assertEqual(result["n_samples"], 4)
        self.assertGreater(result["improvement_vs_baseline"]["rmse_improvement_usd"], 0)
        self.assertGreater(result["improvement_vs_baseline"]["mae_improvement_usd"], 0)
        self.assertEqual(len(result["top_errors"]), 2)
        self.assertEqual(result["top_errors"][0]["PID"], "P003")
        self.assertEqual(result["top_errors"][0]["xgb_abs_error_usd"], 40000.0)

        csv_bytes = evaluation.serialize_predictions_csv(result["records"])
        check = evaluation.verify_predictions_csv(csv_bytes, expected_rows=4)
        self.assertEqual(check["row_count"], 4)
        self.assertEqual(check["max_recalculation_diff_usd"], 0.0)
        self.assertEqual(check["worst_error_row"]["PID"], "P003")

    def test_real_ames_440_test_set_baseline_pipeline(self) -> None:
        schema = data_prep.load_schema(SCHEMA_PATH)
        built = data_prep.build_processed_artifacts(RAW_CSV_PATH.read_bytes(), schema)
        test_feat_rows = list(
            csv.reader(io.StringIO(built["files"]["test/test_features.csv"].decode("utf-8")))
        )
        test_label_rows = list(
            csv.DictReader(io.StringIO(built["files"]["test/test_labels.csv"].decode("utf-8")))
        )
        self.assertEqual(len(test_feat_rows), 440)
        self.assertEqual(len(test_label_rows), 440)

        pids = [r["PID"] for r in test_label_rows]
        y_true = [float(r["SalePrice"]) for r in test_label_rows]
        baseline_mean = built["manifest"]["train_target_reference"]["mean_usd"]
        self.assertEqual(baseline_mean, 180006.3)

        # Dùng dự đoán giả lập có sai lệch nhỏ để kiểm tra hợp đồng 440 dòng
        dummy_xgb = [val + 1000.0 for val in y_true]
        res = evaluation.evaluate_test_set(
            pids=pids,
            feature_rows=test_feat_rows,
            actual_prices=y_true,
            xgb_predictions=dummy_xgb,
            baseline_prediction_usd=baseline_mean,
            top_k_errors=5,
        )
        self.assertEqual(res["n_samples"], 440)
        self.assertEqual(res["xgboost_test"]["rmse_usd"], 1000.0)
        self.assertEqual(res["xgboost_test"]["mae_usd"], 1000.0)

        csv_bytes = evaluation.serialize_predictions_csv(res["records"])
        verified = evaluation.verify_predictions_csv(csv_bytes, expected_rows=440)
        self.assertEqual(verified["row_count"], 440)
        self.assertEqual(verified["max_recalculation_diff_usd"], 0.0)

    def test_notebook06_syntax_and_contracts(self) -> None:
        nb = json.loads(NB06_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 5)

        full_code = ""
        for idx, cell in enumerate(code_cells, start=1):
            src = "".join(cell["source"])
            ast.parse(src, filename=f"{NB06_PATH.name}#cell{idx}")
            full_code += "\n" + src

        for token in (
            "test_features.csv",
            "test_labels.csv",
            "predictions_test.csv",
            "actual_vs_predicted_test.png",
            "Booster",
            "sagemaker-autostop",
        ):
            self.assertIn(token, full_code)


if __name__ == "__main__":
    unittest.main(verbosity=2)
