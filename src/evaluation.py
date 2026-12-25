"""Đánh giá chính thức mô hình trên tập test 440 mẫu Ames Housing (Tuần 3 · Buổi 3.1).

Mô-đun dùng thư viện chuẩn Python để đảm bảo tái lập hoàn toàn giữa kiểm thử cục bộ
và môi trường SageMaker Notebook Instance (conda_python3 / Python 3.10).
"""

from __future__ import annotations

import csv
import io
import math
from typing import Any, Sequence

from modeling_utils import compare_against_baseline, compute_regression_metrics


PREDICTIONS_CSV_COLUMNS = [
    "PID",
    "Gr Liv Area",
    "Lot Area",
    "Overall Qual",
    "Year Built",
    "Full Bath",
    "Garage Cars",
    "actual_price_usd",
    "baseline_pred_usd",
    "baseline_abs_error_usd",
    "xgb_pred_usd",
    "xgb_error_usd",
    "xgb_abs_error_usd",
]


def _format_feature_cell(value: float | int | str, expect_integer: bool = False) -> str:
    num = float(value)
    if expect_integer or num.is_integer():
        return str(int(round(num)))
    return f"{num:.6g}"


def _price_tier(actual_price_usd: float) -> str:
    if actual_price_usd < 150_000.0:
        return "< $150,000"
    if actual_price_usd <= 250_000.0:
        return "$150,000 - $250,000"
    return "> $250,000"


def evaluate_test_set(
    *,
    pids: Sequence[str],
    feature_rows: Sequence[Sequence[float | int | str]],
    actual_prices: Sequence[float],
    xgb_predictions: Sequence[float],
    baseline_prediction_usd: float,
    top_k_errors: int = 5,
) -> dict[str, Any]:
    """Chấm điểm Baseline và XGBoost trên cùng tập test và lập bảng sai số theo từng PID."""
    n = len(pids)
    if not (len(feature_rows) == len(actual_prices) == len(xgb_predictions) == n):
        raise ValueError(
            "Độ dài không khớp giữa pids, feature_rows, actual_prices và xgb_predictions."
        )
    if n == 0:
        raise ValueError("Tập test không được rỗng.")
    if not math.isfinite(baseline_prediction_usd):
        raise ValueError("Giá dự đoán baseline phải là số hữu hạn.")

    actual_floats = [float(v) for v in actual_prices]
    xgb_floats = [float(v) for v in xgb_predictions]
    baseline_floats = [float(baseline_prediction_usd)] * n

    baseline_metrics = compute_regression_metrics(actual_floats, baseline_floats)
    baseline_metrics["baseline_prediction_usd"] = round(float(baseline_prediction_usd), 2)
    xgb_metrics = compute_regression_metrics(actual_floats, xgb_floats)
    improvement = compare_against_baseline(baseline_metrics, xgb_metrics)

    int_flags = [False, False, True, True, True, True]
    records: list[dict[str, Any]] = []
    tier_buckets: dict[str, list[tuple[float, float]]] = {
        "< $150,000": [],
        "$150,000 - $250,000": [],
        "> $250,000": [],
    }

    for pid, feats, y_true, y_xgb in zip(pids, feature_rows, actual_floats, xgb_floats):
        if len(feats) != 6:
            raise ValueError(f"Mỗi mẫu test phải có đúng 6 đặc trưng (PID={pid}).")
        actual_rounded = round(y_true, 2)
        base_rounded = round(float(baseline_prediction_usd), 2)
        xgb_rounded = round(y_xgb, 2)

        base_abs_err = round(abs(base_rounded - actual_rounded), 2)
        xgb_err = round(xgb_rounded - actual_rounded, 2)
        xgb_abs_err = round(abs(xgb_err), 2)

        tier = _price_tier(actual_rounded)
        tier_buckets[tier].append((actual_rounded, xgb_rounded))

        record = {
            "PID": str(pid),
            "Gr Liv Area": _format_feature_cell(feats[0], expect_integer=int_flags[0]),
            "Lot Area": _format_feature_cell(feats[1], expect_integer=int_flags[1]),
            "Overall Qual": _format_feature_cell(feats[2], expect_integer=int_flags[2]),
            "Year Built": _format_feature_cell(feats[3], expect_integer=int_flags[3]),
            "Full Bath": _format_feature_cell(feats[4], expect_integer=int_flags[4]),
            "Garage Cars": _format_feature_cell(feats[5], expect_integer=int_flags[5]),
            "actual_price_usd": actual_rounded,
            "baseline_pred_usd": base_rounded,
            "baseline_abs_error_usd": base_abs_err,
            "xgb_pred_usd": xgb_rounded,
            "xgb_error_usd": xgb_err,
            "xgb_abs_error_usd": xgb_abs_err,
        }
        records.append(record)

    sorted_by_err = sorted(records, key=lambda r: r["xgb_abs_error_usd"], reverse=True)
    top_errors = sorted_by_err[: max(1, int(top_k_errors))]

    tier_summary: dict[str, dict[str, Any]] = {}
    for tier_name, pairs in tier_buckets.items():
        if pairs:
            t_true = [p[0] for p in pairs]
            t_pred = [p[1] for p in pairs]
            tier_summary[tier_name] = compute_regression_metrics(t_true, t_pred)
        else:
            tier_summary[tier_name] = {"n_samples": 0, "rmse_usd": 0.0, "mae_usd": 0.0}

    return {
        "n_samples": n,
        "baseline_test": baseline_metrics,
        "xgboost_test": xgb_metrics,
        "improvement_vs_baseline": improvement,
        "tier_summary": tier_summary,
        "top_errors": top_errors,
        "records": records,
    }


def serialize_predictions_csv(records: Sequence[dict[str, Any]]) -> bytes:
    """Xuất danh sách bản ghi đánh giá thành predictions_test.csv (UTF-8)."""
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=PREDICTIONS_CSV_COLUMNS,
        lineterminator="\n",
    )
    writer.writeheader()
    for row in records:
        formatted = dict(row)
        for money_col in (
            "actual_price_usd",
            "baseline_pred_usd",
            "baseline_abs_error_usd",
            "xgb_pred_usd",
            "xgb_error_usd",
            "xgb_abs_error_usd",
        ):
            formatted[money_col] = f"{float(row[money_col]):.2f}"
        writer.writerow(formatted)
    return buffer.getvalue().encode("utf-8")


def verify_predictions_csv(
    csv_bytes: bytes,
    *,
    expected_rows: int = 440,
) -> dict[str, Any]:
    """Đọc ngược predictions_test.csv và kiểm tra tái tính sai số tuyệt đối trên từng dòng."""
    text = csv_bytes.decode("utf-8")
    reader = csv.DictReader(io.StringIO(text))
    columns = list(reader.fieldnames or [])
    if columns != PREDICTIONS_CSV_COLUMNS:
        raise AssertionError(
            f"Cột predictions_test.csv không khớp: {columns} != {PREDICTIONS_CSV_COLUMNS}"
        )

    rows = list(reader)
    if len(rows) != expected_rows:
        raise AssertionError(f"Số dòng test không khớp: {len(rows)} != {expected_rows}")

    max_diff = 0.0
    for idx, row in enumerate(rows):
        actual = float(row["actual_price_usd"])
        pred = float(row["xgb_pred_usd"])
        reported_err = float(row["xgb_error_usd"])
        reported_abs = float(row["xgb_abs_error_usd"])
        if not all(math.isfinite(x) for x in (actual, pred, reported_err, reported_abs)):
            raise AssertionError(f"Giá trị không hữu hạn ở dòng {idx} (PID={row['PID']}).")

        recomputed_err = round(pred - actual, 2)
        recomputed_abs = round(abs(pred - actual), 2)
        diff = max(abs(recomputed_err - reported_err), abs(recomputed_abs - reported_abs))
        max_diff = max(max_diff, diff)
        if diff > 0.01:
            raise AssertionError(
                f"Sai lệch tái tính tại PID={row['PID']}: {recomputed_abs} vs {reported_abs}"
            )

    first_row = rows[0]
    worst_row = max(rows, key=lambda r: float(r["xgb_abs_error_usd"]))
    return {
        "row_count": len(rows),
        "columns": columns,
        "max_recalculation_diff_usd": round(max_diff, 4),
        "sample_check_first_row": {
            "PID": first_row["PID"],
            "actual_price_usd": float(first_row["actual_price_usd"]),
            "xgb_pred_usd": float(first_row["xgb_pred_usd"]),
            "xgb_abs_error_usd": float(first_row["xgb_abs_error_usd"]),
            "manual_recalc_abs_error_usd": round(
                abs(float(first_row["xgb_pred_usd"]) - float(first_row["actual_price_usd"])),
                2,
            ),
        },
        "worst_error_row": {
            "PID": worst_row["PID"],
            "actual_price_usd": float(worst_row["actual_price_usd"]),
            "xgb_pred_usd": float(worst_row["xgb_pred_usd"]),
            "xgb_abs_error_usd": float(worst_row["xgb_abs_error_usd"]),
        },
    }
