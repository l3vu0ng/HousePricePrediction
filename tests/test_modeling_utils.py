"""Kiểm thử mô-đun đánh giá mô hình, chọn job và notebook Buổi 2.2."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import data_prep  # noqa: E402
import modeling_utils  # noqa: E402


SCHEMA_PATH = ROOT / "src" / "feature_schema.json"
RAW_CSV_PATH = ROOT / "docs" / "evidence" / "week1" / "AmesHousing.csv"
NOTEBOOK_PATH = ROOT / "notebooks" / "03_week2_training_job.ipynb"


class TestWeek2TrainingJob(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = data_prep.load_schema(SCHEMA_PATH)
        cls.prep = data_prep.build_processed_artifacts(RAW_CSV_PATH.read_bytes(), cls.schema)

    def test_metrics_and_baseline_improvement(self) -> None:
        metrics = modeling_utils.compute_regression_metrics([100.0, 200.0], [110.0, 170.0])
        self.assertEqual(metrics["n_samples"], 2)
        # |10| và |-30| -> MAE = 20.0; sqrt((100 + 900)/2) = sqrt(500) = 22.36
        self.assertEqual(metrics["mae_usd"], 20.0)
        self.assertEqual(metrics["rmse_usd"], 22.36)

        baseline = {"rmse_usd": 80000.0, "mae_usd": 58000.0}
        xgb_m = {"rmse_usd": 31000.0, "mae_usd": 21500.0}
        diff = modeling_utils.compare_against_baseline(baseline, xgb_m)
        self.assertEqual(diff["rmse_improvement_usd"], 49000.0)
        self.assertEqual(diff["mae_improvement_usd"], 36500.0)

    def test_real_ames_validation_baseline_and_reference_sample(self) -> None:
        train_rows = self.prep["split_result"]["splits"]["train"]
        val_rows = self.prep["split_result"]["splits"]["validation"]

        y_train = [r["SalePrice"] for r in train_rows]
        y_val = [r["SalePrice"] for r in val_rows]

        baseline = modeling_utils.compute_baseline_metrics(y_train, y_val)
        self.assertEqual(baseline["n_samples"], 439)
        self.assertEqual(baseline["baseline_prediction_usd"], 180006.30)
        self.assertGreater(baseline["rmse_usd"], baseline["mae_usd"])

        first_val = val_rows[0]
        feat_cols = [f["source_column"] for f in sorted(self.schema["features"], key=lambda x: x["position"])]
        sample = modeling_utils.build_reference_validation_sample(
            pid=first_val["PID"],
            feature_values=[first_val[c] for c in feat_cols],
            actual_price_usd=first_val["SalePrice"],
            notebook_predicted_price_usd=123456.789,
            schema=self.schema,
        )
        self.assertEqual(sample["pid"], "0526350040")
        self.assertEqual(sample["csv_row"], "896,11622,5,1961,1,1")
        self.assertEqual(
            sample["json_payload"],
            {
                "living_area_sqft": 896,
                "lot_area_sqft": 11622,
                "overall_quality": 5,
                "year_built": 1961,
                "full_bath": 1,
                "garage_cars": 1,
            },
        )
        self.assertEqual(sample["actual_price_usd"], 105000.0)
        self.assertEqual(sample["notebook_predicted_price_usd"], 123456.79)

    def test_select_best_training_run_tiebreaker(self) -> None:
        runs = [
            {"job_name": "job-failed", "status": "Failed", "validation_metrics": {"rmse_usd": 1.0, "mae_usd": 1.0}},
            {"job_name": "job-d4", "status": "Completed", "validation_metrics": {"rmse_usd": 31000.0, "mae_usd": 20500.0}},
            {"job_name": "job-d6", "status": "Completed", "validation_metrics": {"rmse_usd": 31000.0, "mae_usd": 20100.0}},
        ]
        chosen = modeling_utils.select_best_training_run(runs)
        self.assertEqual(chosen["job_name"], "job-d6")

    def test_training_job_params_validation(self) -> None:
        params = modeling_utils.build_xgboost_training_job_params(
            training_job_name="hpp-xgb-run-test-d4",
            role_arn="arn:aws:iam::339713166540:role/LabRole",
            image_uri=modeling_utils.DEFAULT_XGBOOST_IMAGE_URI_US_EAST_1,
            train_s3_uri="s3://hpp-24110391-use1-280606/processed/ames-v1-seed42/train/train.csv",
            validation_s3_uri="s3://hpp-24110391-use1-280606/processed/ames-v1-seed42/validation/validation.csv",
            output_s3_uri="s3://hpp-24110391-use1-280606/models/run-test/",
            max_depth=4,
        )
        self.assertEqual(params["ResourceConfig"]["InstanceType"], "ml.m5.large")
        self.assertEqual(params["StoppingCondition"]["MaxRuntimeInSeconds"], 1800)
        self.assertEqual(params["HyperParameters"]["max_depth"], "4")
        self.assertEqual(params["HyperParameters"]["num_round"], "150")
        self.assertEqual(params["HyperParameters"]["eta"], "0.1")
        self.assertEqual(len(params["Tags"]), 2)

        with self.assertRaises(ValueError):
            modeling_utils.build_xgboost_training_job_params(
                training_job_name="bad",
                role_arn="arn:aws:iam::339713166540:role/LabRole",
                image_uri=modeling_utils.DEFAULT_XGBOOST_IMAGE_URI_US_EAST_1,
                train_s3_uri="s3://bucket/processed/train/",
                validation_s3_uri="s3://bucket/processed/validation/",
                output_s3_uri="s3://bucket/models/run/",
            )

    def test_training_notebook_syntax_and_contracts(self) -> None:
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 6)

        full_code = ""
        string_literals: list[str] = []
        for idx, cell in enumerate(code_cells, start=1):
            source = "".join(cell["source"])
            tree = ast.parse(source, filename=f"{NOTEBOOK_PATH.name}#cell{idx}")
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    string_literals.append(node.value)
            full_code += "\n" + source

        self.assertIn("sagemaker-xgboost:1.7-1", full_code)
        self.assertIn("train/train.csv", full_code)
        self.assertIn("validation/validation.csv", full_code)
        self.assertIn("ml.m5.large", full_code)
        self.assertIn("selected_model_manifest.json", full_code)
        self.assertFalse(any("test_labels.csv" in lit for lit in string_literals))


if __name__ == "__main__":
    unittest.main(verbosity=2)
