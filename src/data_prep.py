"""Làm sạch và chia tập dữ liệu Ames Housing cho Amazon SageMaker XGBoost (Buổi 2.1).

Mô-đun dùng thư viện chuẩn Python để đảm bảo tính tái lập hoàn toàn giữa môi trường cục bộ
và SageMaker Notebook Instance (conda_python3 / Python 3.10).
"""

from __future__ import annotations

import argparse
import collections
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import random
from typing import Any


MISSING_TOKENS = {"", "NA", "N/A", "NULL", "NAN", "NONE"}


def load_schema(schema_path: str | Path) -> dict[str, Any]:
    """Đọc tệp feature_schema.json."""
    with Path(schema_path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    text = str(value).strip()
    return text.upper() in MISSING_TOKENS


def _parse_numeric(value: Any) -> float | None:
    if _is_missing(value):
        return None
    try:
        parsed = float(str(value).strip())
    except ValueError:
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _format_number(value: float, expect_integer: bool = False) -> str:
    """Định dạng số sạch cho CSV suy luận/huấn luyện (tránh '.0' với số nguyên)."""
    if expect_integer or float(value).is_integer():
        return str(int(round(value)))
    return f"{value:.6g}"


def _validate_feature_value(raw_value: Any, spec: dict[str, Any]) -> tuple[float | None, str | None]:
    if _is_missing(raw_value):
        return None, f"missing_feature:{spec['source_column']}"

    parsed = _parse_numeric(raw_value)
    if parsed is None:
        return None, f"non_numeric_feature:{spec['source_column']}"

    if spec.get("type") == "integer" and not parsed.is_integer():
        return None, f"non_integer_feature:{spec['source_column']}"

    if "min_exclusive" in spec and not (parsed > spec["min_exclusive"]):
        return None, f"out_of_range_feature:{spec['source_column']}"

    if "min_inclusive" in spec and parsed < spec["min_inclusive"]:
        return None, f"out_of_range_feature:{spec['source_column']}"

    if "max_inclusive" in spec and parsed > spec["max_inclusive"]:
        return None, f"out_of_range_feature:{spec['source_column']}"

    return parsed, None


def clean_ames_rows(
    raw_bytes: bytes,
    schema: dict[str, Any],
    delimiter: str = ",",
) -> dict[str, Any]:
    """Đọc bytes CSV gốc, kiểm tra chất lượng dữ liệu và loại bỏ dòng không hợp lệ."""
    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    columns = list(reader.fieldnames or [])

    id_col = schema["dataset"]["id_column"]
    target_col = schema["dataset"]["target_column"]
    feature_specs = sorted(schema["features"], key=lambda item: item["position"])
    feature_cols = [spec["source_column"] for spec in feature_specs]
    required_cols = [id_col, *feature_cols, target_col]

    missing_cols = [col for col in required_cols if col not in columns]
    if missing_cols:
        raise ValueError(f"Thiếu cột bắt buộc: {missing_cols}. Các cột đọc được: {columns}")

    raw_rows = list(reader)
    exact_duplicate_rows = len(raw_rows) - len(
        {tuple(row.get(col, "") for col in columns) for row in raw_rows}
    )

    raw_pids = [str(row.get(id_col, "")).strip() for row in raw_rows if not _is_missing(row.get(id_col))]
    pid_counts = collections.Counter(raw_pids)
    duplicate_pid_groups = {pid: cnt for pid, cnt in pid_counts.items() if cnt > 1}

    missing_by_column = {col: 0 for col in required_cols}
    for row in raw_rows:
        for col in required_cols:
            if _is_missing(row.get(col)):
                missing_by_column[col] += 1

    dropped_by_reason: collections.Counter[str] = collections.Counter()
    dropped_records: list[dict[str, Any]] = []
    clean_rows: list[dict[str, Any]] = []

    for row_index, row in enumerate(raw_rows):
        reasons: list[str] = []

        raw_pid = row.get(id_col)
        pid_value = "" if _is_missing(raw_pid) else str(raw_pid).strip()
        if not pid_value:
            reasons.append("missing_pid")

        raw_target = row.get(target_col)
        target_value = _parse_numeric(raw_target)
        if _is_missing(raw_target):
            reasons.append("missing_label")
        elif target_value is None or target_value <= 0:
            reasons.append("invalid_label")

        parsed_features: dict[str, float] = {}
        for spec in feature_specs:
            col_name = spec["source_column"]
            val, err = _validate_feature_value(row.get(col_name), spec)
            if err is not None:
                reasons.append(err)
            else:
                assert val is not None
                parsed_features[col_name] = val

        if reasons:
            for reason in reasons:
                dropped_by_reason[reason] += 1
            dropped_records.append(
                {
                    "row_index": row_index,
                    "order": row.get("Order"),
                    "pid": pid_value or None,
                    "reasons": reasons,
                }
            )
            continue

        assert target_value is not None
        clean_record: dict[str, Any] = {id_col: pid_value, target_col: target_value}
        clean_record.update(parsed_features)
        clean_rows.append(clean_record)

    return {
        "source_sha256": raw_sha256,
        "source_bytes": len(raw_bytes),
        "source_rows": len(raw_rows),
        "source_columns": len(columns),
        "exact_duplicate_rows": exact_duplicate_rows,
        "duplicate_pid_count": len(duplicate_pid_groups),
        "duplicate_pid_groups": duplicate_pid_groups,
        "missing_by_column": missing_by_column,
        "dropped_row_count": len(dropped_records),
        "dropped_by_reason": dict(sorted(dropped_by_reason.items())),
        "dropped_records": dropped_records,
        "clean_rows": clean_rows,
    }


def split_by_pid(
    clean_rows: list[dict[str, Any]],
    schema: dict[str, Any],
) -> dict[str, Any]:
    """Chia tập 70/15/15 theo nhóm PID với seed cố định để tránh rò rỉ dữ liệu."""
    split_cfg = schema["split"]
    id_col = split_cfg["group_column"]
    seed = int(split_cfg["seed"])
    train_ratio = float(split_cfg["train_ratio"])
    val_ratio = float(split_cfg["validation_ratio"])
    test_ratio = float(split_cfg["test_ratio"])

    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, rel_tol=1e-9):
        raise ValueError("Tổng tỷ lệ train + validation + test phải bằng 1.0")

    unique_pids = sorted({row[id_col] for row in clean_rows})
    rng = random.Random(seed)
    rng.shuffle(unique_pids)

    total_groups = len(unique_pids)
    n_train = round(total_groups * train_ratio)
    n_val = round(total_groups * val_ratio)

    train_pid_set = set(unique_pids[:n_train])
    val_pid_set = set(unique_pids[n_train : n_train + n_val])
    test_pid_set = set(unique_pids[n_train + n_val :])

    intersections = {
        "train_validation": len(train_pid_set & val_pid_set),
        "train_test": len(train_pid_set & test_pid_set),
        "validation_test": len(val_pid_set & test_pid_set),
    }
    if any(count != 0 for count in intersections.values()):
        raise AssertionError(f"Các tập PID bị giao nhau: {intersections}")

    train_rows = [row for row in clean_rows if row[id_col] in train_pid_set]
    val_rows = [row for row in clean_rows if row[id_col] in val_pid_set]
    test_rows = [row for row in clean_rows if row[id_col] in test_pid_set]

    if len(train_rows) + len(val_rows) + len(test_rows) != len(clean_rows):
        raise AssertionError("Tổng số dòng sau khi chia không khớp với dữ liệu sạch.")

    total_clean = len(clean_rows)
    return {
        "splits": {
            "train": train_rows,
            "validation": val_rows,
            "test": test_rows,
        },
        "pids": {
            "train": sorted(train_pid_set),
            "validation": sorted(val_pid_set),
            "test": sorted(test_pid_set),
        },
        "summary": {
            "total_clean_rows": total_clean,
            "total_unique_pids": total_groups,
            "train_rows": len(train_rows),
            "validation_rows": len(val_rows),
            "test_rows": len(test_rows),
            "train_unique_pids": len(train_pid_set),
            "validation_unique_pids": len(val_pid_set),
            "test_unique_pids": len(test_pid_set),
            "actual_ratios": {
                "train": round(len(train_rows) / total_clean, 6),
                "validation": round(len(val_rows) / total_clean, 6),
                "test": round(len(test_rows) / total_clean, 6),
            },
            "pairwise_pid_intersections": intersections,
        },
    }


def _to_csv_bytes(rows: list[list[str]], header: list[str] | None = None) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    if header is not None:
        writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def build_processed_artifacts(
    raw_bytes: bytes,
    schema: dict[str, Any],
    *,
    bucket: str = "",
    region: str = "us-east-1",
    account_id: str = "",
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    """Chạy toàn bộ pipeline làm sạch, chia tập và đóng gói artifact CSV/JSON."""
    cleaning = clean_ames_rows(raw_bytes, schema)
    split_result = split_by_pid(cleaning["clean_rows"], schema)

    id_col = schema["dataset"]["id_column"]
    target_col = schema["dataset"]["target_column"]
    feature_specs = sorted(schema["features"], key=lambda item: item["position"])
    feature_cols = [spec["source_column"] for spec in feature_specs]
    int_flags = {spec["source_column"]: spec.get("type") == "integer" for spec in feature_specs}

    def format_feature_cells(row: dict[str, Any]) -> list[str]:
        return [_format_number(row[col], expect_integer=int_flags[col]) for col in feature_cols]

    def format_labeled_cells(row: dict[str, Any]) -> list[str]:
        return [_format_number(row[target_col]), *format_feature_cells(row)]

    train_rows = split_result["splits"]["train"]
    val_rows = split_result["splits"]["validation"]
    test_rows = split_result["splits"]["test"]

    files: dict[str, bytes] = {
        "train/train.csv": _to_csv_bytes([format_labeled_cells(r) for r in train_rows]),
        "validation/validation.csv": _to_csv_bytes([format_labeled_cells(r) for r in val_rows]),
        "validation/validation_features.csv": _to_csv_bytes([format_feature_cells(r) for r in val_rows]),
        "validation/validation_with_pid.csv": _to_csv_bytes(
            [[r[id_col], *format_feature_cells(r), _format_number(r[target_col])] for r in val_rows],
            header=[id_col, *feature_cols, target_col],
        ),
        "test/test_features.csv": _to_csv_bytes([format_feature_cells(r) for r in test_rows]),
        "test/test_labels.csv": _to_csv_bytes(
            [[r[id_col], _format_number(r[target_col])] for r in test_rows],
            header=[id_col, target_col],
        ),
        "feature_schema.json": (json.dumps(schema, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        "split_pids.json": (json.dumps(split_result["pids"], indent=2) + "\n").encode("utf-8"),
    }

    timestamp = created_at_utc or datetime.now(timezone.utc).isoformat()
    data_id = schema["data_id"]
    prefix = f"processed/{data_id}"

    artifact_index = {}
    for rel_path, payload in files.items():
        s3_uri = f"s3://{bucket}/{prefix}/{rel_path}" if bucket else f"{prefix}/{rel_path}"
        artifact_index[rel_path] = {
            "s3_uri": s3_uri,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    train_prices = [r[target_col] for r in train_rows]
    manifest = {
        "data_id": data_id,
        "schema_version": schema["schema_version"],
        "created_at_utc": timestamp,
        "account_id": account_id,
        "region": region,
        "source": {
            "bucket": bucket,
            "key": schema["dataset"]["s3_raw_key"],
            "source_url": schema["dataset"]["source_url"],
            "sha256": cleaning["source_sha256"],
            "bytes": cleaning["source_bytes"],
            "rows": cleaning["source_rows"],
            "columns": cleaning["source_columns"],
        },
        "cleaning_summary": {
            "exact_duplicate_rows": cleaning["exact_duplicate_rows"],
            "duplicate_pid_count": cleaning["duplicate_pid_count"],
            "missing_by_column": cleaning["missing_by_column"],
            "dropped_row_count": cleaning["dropped_row_count"],
            "dropped_by_reason": cleaning["dropped_by_reason"],
            "dropped_records": cleaning["dropped_records"],
            "clean_rows": len(cleaning["clean_rows"]),
        },
        "split_config": schema["split"],
        "split_summary": split_result["summary"],
        "train_target_reference": {
            "note": "Chỉ tính trên tập train; nhãn test được giữ riêng cho Tuần 3.",
            "mean_usd": round(sum(train_prices) / len(train_prices), 2),
            "min_usd": min(train_prices),
            "max_usd": max(train_prices),
        },
        "artifacts": artifact_index,
    }

    files["split_manifest.json"] = (
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    return {
        "files": files,
        "manifest": manifest,
        "cleaning": cleaning,
        "split_result": split_result,
    }


def verify_processed_files(
    files: dict[str, bytes],
    schema: dict[str, Any],
) -> dict[str, Any]:
    """Đọc ngược toàn bộ tệp CSV/JSON đã xuất và kiểm tra số dòng, số cột, thứ tự cột và PID."""
    manifest = json.loads(files["split_manifest.json"].decode("utf-8"))
    pids = json.loads(files["split_pids.json"].decode("utf-8"))
    saved_schema = json.loads(files["feature_schema.json"].decode("utf-8"))
    assert saved_schema == schema, "feature_schema.json đọc ngược không khớp schema chuẩn."

    expected_features = len(schema["features"])
    expected_train_cols = 1 + expected_features  # nhãn ở cột đầu + 6 đặc trưng

    def parse_no_header_csv(payload: bytes) -> list[list[str]]:
        lines = list(csv.reader(io.StringIO(payload.decode("utf-8"))))
        assert len(lines) > 0, "Tệp CSV rỗng."
        # Đảm bảo không có dòng header (mọi ô dòng đầu đều phải chuyển được sang float hữu hạn)
        for cell in lines[0]:
            val = float(cell)
            assert math.isfinite(val), f"Giá trị không hữu hạn ở dòng đầu: {cell}"
        return lines

    train_lines = parse_no_header_csv(files["train/train.csv"])
    val_lines = parse_no_header_csv(files["validation/validation.csv"])
    val_feat_lines = parse_no_header_csv(files["validation/validation_features.csv"])
    test_feat_lines = parse_no_header_csv(files["test/test_features.csv"])

    test_label_rows = list(csv.DictReader(io.StringIO(files["test/test_labels.csv"].decode("utf-8"))))
    val_pid_rows = list(csv.DictReader(io.StringIO(files["validation/validation_with_pid.csv"].decode("utf-8"))))

    summary = manifest["split_summary"]
    assert len(train_lines) == summary["train_rows"]
    assert len(val_lines) == summary["validation_rows"]
    assert len(val_feat_lines) == summary["validation_rows"]
    assert len(val_pid_rows) == summary["validation_rows"]
    assert len(test_feat_lines) == summary["test_rows"]
    assert len(test_label_rows) == summary["test_rows"]

    assert all(len(row) == expected_train_cols for row in train_lines), "Mỗi dòng train phải có đúng 7 cột."
    assert all(len(row) == expected_train_cols for row in val_lines), "Mỗi dòng validation phải có đúng 7 cột."
    assert all(len(row) == expected_features for row in val_feat_lines), "Mỗi dòng validation_features phải có đúng 6 cột."
    assert all(len(row) == expected_features for row in test_feat_lines), "Mỗi dòng test_features phải có đúng 6 cột."

    # Xác nhận thứ tự cột của validation.csv[1:] khớp tuyệt đối với validation_features.csv
    for idx, (labeled_row, feat_row) in enumerate(zip(val_lines, val_feat_lines)):
        assert labeled_row[1:] == feat_row, f"Lệch đặc trưng validation tại dòng {idx}."

    # Xác nhận 3 tập PID không giao nhau theo từng cặp
    train_set, val_set, test_set = set(pids["train"]), set(pids["validation"]), set(pids["test"])
    assert len(train_set & val_set) == 0
    assert len(train_set & test_set) == 0
    assert len(val_set & test_set) == 0

    return {
        "train_rows": len(train_lines),
        "train_cols": len(train_lines[0]),
        "validation_rows": len(val_lines),
        "validation_cols": len(val_lines[0]),
        "validation_feature_cols": len(val_feat_lines[0]),
        "test_rows": len(test_feat_lines),
        "test_feature_cols": len(test_feat_lines[0]),
        "test_label_rows": len(test_label_rows),
        "pid_disjoint_verified": True,
        "sample_train_row": ",".join(train_lines[0]),
        "sample_inference_row": ",".join(val_feat_lines[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy quy trình làm sạch và chia tập Ames Housing cục bộ.")
    parser.add_argument("--input", required=True, help="Đường dẫn tới AmesHousing.csv")
    parser.add_argument(
        "--schema",
        default=str(Path(__file__).resolve().parent / "feature_schema.json"),
        help="Đường dẫn tới feature_schema.json",
    )
    parser.add_argument("--output-dir", default="", help="Thư mục xuất tệp (bỏ trống nếu chỉ chạy kiểm tra)")
    args = parser.parse_args()

    schema = load_schema(args.schema)
    raw_bytes = Path(args.input).read_bytes()
    result = build_processed_artifacts(raw_bytes, schema)
    verification = verify_processed_files(result["files"], schema)

    if args.output_dir:
        out_root = Path(args.output_dir)
        for rel_path, content in result["files"].items():
            target = out_root / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)

    print(json.dumps({"manifest_summary": result["manifest"]["split_summary"], "verification": verification}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
