"""Kiểm thử quy trình làm sạch, chia tập và cấu trúc notebook cho Buổi 2.1."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import data_prep  # noqa: E402


SCHEMA_PATH = ROOT / "src" / "feature_schema.json"
RAW_CSV_PATH = ROOT / "docs" / "evidence" / "week1" / "AmesHousing.csv"
NOTEBOOK_PATH = ROOT / "notebooks" / "02_week2_data_prep.ipynb"


class TestWeek2DataPrep(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = data_prep.load_schema(SCHEMA_PATH)
        cls.raw_bytes = RAW_CSV_PATH.read_bytes()

    def test_feature_schema_contract(self) -> None:
        features = sorted(self.schema["features"], key=lambda item: item["position"])
        self.assertEqual(
            [f["source_column"] for f in features],
            ["Gr Liv Area", "Lot Area", "Overall Qual", "Year Built", "Full Bath", "Garage Cars"],
        )
        self.assertEqual(
            [f["api_field"] for f in features],
            [
                "living_area_sqft",
                "lot_area_sqft",
                "overall_quality",
                "year_built",
                "full_bath",
                "garage_cars",
            ],
        )
        self.assertEqual(self.schema["split"]["seed"], 42)
        self.assertEqual(self.schema["split"]["group_column"], "PID")
        self.assertFalse(self.schema["sagemaker_csv_format"]["has_header"])

    def test_real_ames_housing_cleaning_split_and_roundtrip(self) -> None:
        result = data_prep.build_processed_artifacts(
            self.raw_bytes,
            self.schema,
            bucket="hpp-24110391-use1-280606",
            region="us-east-1",
            account_id="339713166540",
            created_at_utc="2026-12-17T00:00:00+00:00",
        )
        manifest = result["manifest"]

        # Xác nhận bản gốc khớp Week 1
        self.assertEqual(manifest["source"]["rows"], 2930)
        self.assertEqual(manifest["source"]["columns"], 82)
        self.assertEqual(
            manifest["source"]["sha256"],
            "490d17d6d673c693de750981f4cb5b44c7594854c6da45dc85628dc0cffbb1b2",
        )

        # Xác nhận làm sạch: chỉ có 1 dòng thiếu Garage Cars (PID 0910201180)
        cleaning = manifest["cleaning_summary"]
        self.assertEqual(cleaning["exact_duplicate_rows"], 0)
        self.assertEqual(cleaning["duplicate_pid_count"], 0)
        self.assertEqual(cleaning["dropped_row_count"], 1)
        self.assertEqual(cleaning["dropped_by_reason"], {"missing_feature:Garage Cars": 1})
        self.assertEqual(cleaning["dropped_records"][0]["pid"], "0910201180")
        self.assertEqual(cleaning["clean_rows"], 2929)

        # Xác nhận chia tập 70/15/15 và giao PID bằng 0
        split_summary = manifest["split_summary"]
        self.assertEqual(split_summary["train_rows"], 2050)
        self.assertEqual(split_summary["validation_rows"], 439)
        self.assertEqual(split_summary["test_rows"], 440)
        self.assertEqual(
            split_summary["pairwise_pid_intersections"],
            {"train_validation": 0, "train_test": 0, "validation_test": 0},
        )

        # Kiểm tra đọc ngược CSV/JSON
        verification = data_prep.verify_processed_files(result["files"], self.schema)
        self.assertEqual(verification["train_cols"], 7)
        self.assertEqual(verification["validation_cols"], 7)
        self.assertEqual(verification["validation_feature_cols"], 6)
        self.assertEqual(verification["test_feature_cols"], 6)
        self.assertTrue(verification["pid_disjoint_verified"])

        # Kiểm tra tính tất định (seed = 42)
        second = data_prep.build_processed_artifacts(
            self.raw_bytes,
            self.schema,
            bucket="hpp-24110391-use1-280606",
            region="us-east-1",
            account_id="339713166540",
            created_at_utc="2026-12-17T00:00:00+00:00",
        )
        for name in ("train/train.csv", "validation/validation.csv", "test/test_features.csv", "split_pids.json"):
            self.assertEqual(result["files"][name], second["files"][name])

    def test_duplicate_pid_stays_in_same_split_and_invalid_rows_dropped(self) -> None:
        header = "Order,PID,Gr Liv Area,Lot Area,Overall Qual,Year Built,Full Bath,Garage Cars,SalePrice\n"
        valid_rows = []
        # 20 nhóm PID, trong đó P001 xuất hiện 3 lần để kiểm tra gom nhóm theo PID
        for i in range(1, 21):
            pid = f"P{i:03d}"
            valid_rows.append(f"{i},{pid},1500,8000,7,2000,2,2,200000")
        valid_rows.append("21,P001,1550,8000,7,2000,2,2,205000")
        valid_rows.append("22,P001,1600,8000,7,2000,2,2,210000")

        invalid_rows = [
            "23,P901,1500,8000,7,2000,2,,200000",        # thiếu Garage Cars
            "24,P902,1500,8000,11,2000,2,2,200000",      # Overall Qual > 10
            "25,P903,0,8000,7,2000,2,2,200000",          # Gr Liv Area <= 0
            "26,P904,1500,8000,7,2000,1.5,2,200000",     # Full Bath không nguyên
            "27,P905,1500,8000,7,2000,2,2,-10",          # SalePrice <= 0
            "28,P906,1500,8000,7,2000,2,2,NA",           # thiếu SalePrice
        ]

        synthetic_bytes = (header + "\n".join(valid_rows + invalid_rows) + "\n").encode("utf-8")
        result = data_prep.build_processed_artifacts(synthetic_bytes, self.schema)
        cleaning = result["manifest"]["cleaning_summary"]

        self.assertEqual(cleaning["dropped_row_count"], 6)
        self.assertEqual(cleaning["duplicate_pid_count"], 1)
        self.assertEqual(cleaning["clean_rows"], 22)
        self.assertEqual(cleaning["dropped_by_reason"]["missing_feature:Garage Cars"], 1)
        self.assertEqual(cleaning["dropped_by_reason"]["out_of_range_feature:Overall Qual"], 1)
        self.assertEqual(cleaning["dropped_by_reason"]["out_of_range_feature:Gr Liv Area"], 1)
        self.assertEqual(cleaning["dropped_by_reason"]["non_integer_feature:Full Bath"], 1)
        self.assertEqual(cleaning["dropped_by_reason"]["invalid_label"], 1)
        self.assertEqual(cleaning["dropped_by_reason"]["missing_label"], 1)

        # Xác nhận P001 chỉ xuất hiện trong đúng 1 tập và giữ đủ 3 dòng
        splits = result["split_result"]["splits"]
        p001_counts = {
            name: sum(1 for row in rows if row["PID"] == "P001")
            for name, rows in splits.items()
        }
        self.assertEqual(sorted(p001_counts.values()), [0, 0, 3])
        data_prep.verify_processed_files(result["files"], self.schema)

    def test_notebook_syntax_and_schema_sync(self) -> None:
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 6)

        schema_found = None
        for idx, cell in enumerate(code_cells, start=1):
            source = "".join(cell["source"])
            tree = ast.parse(source, filename=f"{NOTEBOOK_PATH.name}#cell{idx}")
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id == "FEATURE_SCHEMA":
                            # Đánh giá phần tử tĩnh với DATA_ID và RAW_KEY
                            ns = {"DATA_ID": self.schema["data_id"], "RAW_KEY": self.schema["dataset"]["s3_raw_key"]}
                            exec(compile(ast.Module(body=[node], type_ignores=[]), "<schema>", "exec"), ns)
                            schema_found = ns["FEATURE_SCHEMA"]

        self.assertIsNotNone(schema_found, "Không tìm thấy FEATURE_SCHEMA trong notebook.")
        self.assertEqual(schema_found, self.schema)


if __name__ == "__main__":
    unittest.main(verbosity=2)
