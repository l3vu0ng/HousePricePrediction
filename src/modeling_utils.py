"""Hàm tiện ích đánh giá mô hình, chọn job và dựng cấu hình SageMaker Training Job (Buổi 2.2)."""

from __future__ import annotations

import math
from typing import Any, Sequence


DEFAULT_XGBOOST_IMAGE_URI_US_EAST_1 = (
    "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.7-1"
)

PROJECT_TAGS = [
    {"Key": "Project", "Value": "HousePricePrediction"},
    {"Key": "Owner", "Value": "24110391"},
]


def compute_regression_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> dict[str, Any]:
    """Tính MAE và RMSE bằng USD theo công thức mục 3.2 (e_i = y_hat_i - y_i)."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Độ dài không khớp: y_true={len(y_true)}, y_pred={len(y_pred)}")
    n = len(y_true)
    if n == 0:
        raise ValueError("Danh sách đánh giá không được rỗng.")

    abs_errors: list[float] = []
    sq_errors: list[float] = []
    for actual, pred in zip(y_true, y_pred):
        if not (math.isfinite(actual) and math.isfinite(pred)):
            raise ValueError("Phát hiện giá trị không hữu hạn khi tính chỉ số.")
        err = float(pred) - float(actual)
        abs_errors.append(abs(err))
        sq_errors.append(err * err)

    mae = sum(abs_errors) / n
    rmse = math.sqrt(sum(sq_errors) / n)
    return {
        "n_samples": n,
        "rmse_usd": round(rmse, 2),
        "mae_usd": round(mae, 2),
    }


def compute_baseline_metrics(
    train_targets: Sequence[float],
    eval_targets: Sequence[float],
) -> dict[str, Any]:
    """Tính giá trị trung bình trên train và chấm baseline trên tập đánh giá."""
    if not train_targets:
        raise ValueError("Tập train không được rỗng.")
    train_mean = sum(float(v) for v in train_targets) / len(train_targets)
    preds = [train_mean] * len(eval_targets)
    metrics = compute_regression_metrics(eval_targets, preds)
    metrics["baseline_prediction_usd"] = round(train_mean, 2)
    return metrics


def compare_against_baseline(
    baseline_metrics: dict[str, Any],
    model_metrics: dict[str, Any],
) -> dict[str, float]:
    """Tính mức giảm sai số theo công thức `baseline - XGBoost` (dương là cải thiện)."""
    return {
        "rmse_improvement_usd": round(
            float(baseline_metrics["rmse_usd"]) - float(model_metrics["rmse_usd"]),
            2,
        ),
        "mae_improvement_usd": round(
            float(baseline_metrics["mae_usd"]) - float(model_metrics["mae_usd"]),
            2,
        ),
    }


def select_best_training_run(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Chọn job có validation RMSE thấp nhất; nếu hòa thì phân hạng bằng validation MAE."""
    completed = [run for run in runs if run.get("status") == "Completed"]
    if not completed:
        raise ValueError("Không có training job nào ở trạng thái Completed để chọn.")
    return min(
        completed,
        key=lambda r: (
            float(r["validation_metrics"]["rmse_usd"]),
            float(r["validation_metrics"]["mae_usd"]),
        ),
    )


def build_xgboost_training_job_params(
    *,
    training_job_name: str,
    role_arn: str,
    image_uri: str,
    train_s3_uri: str,
    validation_s3_uri: str,
    output_s3_uri: str,
    max_depth: int = 4,
    num_round: int = 150,
    eta: float = 0.1,
    instance_type: str = "ml.m5.large",
    instance_count: int = 1,
    volume_size_gb: int = 10,
    max_runtime_seconds: int = 1800,
) -> dict[str, Any]:
    """Dựng tham số chuẩn cho boto3.client('sagemaker').create_training_job."""
    if not train_s3_uri.endswith(".csv") or not validation_s3_uri.endswith(".csv"):
        raise ValueError(
            "Truyền URI cụ thể tới tệp train.csv và validation.csv để tránh SageMaker đọc nhầm các tệp phụ."
        )

    return {
        "TrainingJobName": training_job_name,
        "RoleArn": role_arn,
        "AlgorithmSpecification": {
            "TrainingImage": image_uri,
            "TrainingInputMode": "File",
        },
        "HyperParameters": {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "num_round": str(int(num_round)),
            "max_depth": str(int(max_depth)),
            "eta": str(eta),
        },
        "InputDataConfig": [
            {
                "ChannelName": "train",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": train_s3_uri,
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
                "ContentType": "text/csv",
            },
            {
                "ChannelName": "validation",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": validation_s3_uri,
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
                "ContentType": "text/csv",
            },
        ],
        "OutputDataConfig": {
            "S3OutputPath": output_s3_uri,
        },
        "ResourceConfig": {
            "InstanceType": instance_type,
            "InstanceCount": int(instance_count),
            "VolumeSizeInGB": int(volume_size_gb),
        },
        "StoppingCondition": {
            "MaxRuntimeInSeconds": int(max_runtime_seconds),
        },
        "Tags": list(PROJECT_TAGS),
    }


def build_reference_validation_sample(
    *,
    pid: str,
    feature_values: Sequence[float | int],
    actual_price_usd: float,
    notebook_predicted_price_usd: float,
    schema: dict[str, Any],
) -> dict[str, Any]:
    """Tạo mẫu validation chuẩn để đối chiếu giữa Notebook, Endpoint và API ở Tuần 2–3."""
    feature_specs = sorted(schema["features"], key=lambda item: item["position"])
    if len(feature_values) != len(feature_specs):
        raise ValueError("Số đặc trưng không khớp với feature_schema.json.")

    json_payload: dict[str, int | float] = {}
    csv_cells: list[str] = []
    for spec, val in zip(feature_specs, feature_values):
        if spec.get("type") == "integer" or float(val).is_integer():
            clean_val: int | float = int(round(float(val)))
            csv_cells.append(str(clean_val))
        else:
            clean_val = float(val)
            csv_cells.append(f"{clean_val:.6g}")
        json_payload[spec["api_field"]] = clean_val

    return {
        "pid": str(pid),
        "csv_row": ",".join(csv_cells),
        "json_payload": json_payload,
        "actual_price_usd": round(float(actual_price_usd), 2),
        "notebook_predicted_price_usd": round(float(notebook_predicted_price_usd), 2),
        "notebook_predicted_price_raw": float(notebook_predicted_price_usd),
    }
