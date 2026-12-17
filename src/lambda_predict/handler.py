"""AWS Lambda handler cho dịch vụ dự đoán giá nhà (API Gateway HTTP API v2.0 -> SageMaker Endpoint)."""

from __future__ import annotations

import base64
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any
import uuid


logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)
logger.setLevel(logging.INFO)

_RUNTIME_CLIENT = None
_CACHED_SCHEMA: dict[str, Any] | None = None


def _load_schema() -> dict[str, Any]:
    global _CACHED_SCHEMA
    if _CACHED_SCHEMA is not None:
        return _CACHED_SCHEMA

    here = Path(__file__).resolve().parent
    candidates = [
        here / "feature_schema.json",
        here.parent / "feature_schema.json",
    ]
    for path in candidates:
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                _CACHED_SCHEMA = json.load(handle)
                return _CACHED_SCHEMA

    raise FileNotFoundError("Không tìm thấy feature_schema.json trong gói triển khai Lambda.")


def _get_runtime_client():
    global _RUNTIME_CLIENT
    if _RUNTIME_CLIENT is None:
        import boto3

        region = os.environ.get("AWS_REGION") or os.environ.get("REGION") or "us-east-1"
        _RUNTIME_CLIENT = boto3.client("sagemaker-runtime", region_name=region)
    return _RUNTIME_CLIENT


def _json_response(status_code: int, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(payload, ensure_ascii=False),
    }


def _extract_request_id(event: dict[str, Any], context: Any) -> str:
    req_ctx = event.get("requestContext")
    if isinstance(req_ctx, dict) and req_ctx.get("requestId"):
        return str(req_ctx["requestId"])
    aws_req_id = getattr(context, "aws_request_id", None)
    if aws_req_id:
        return str(aws_req_id)
    return str(uuid.uuid4())


def _parse_event_body(event: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    raw_body = event.get("body")
    if raw_body is None:
        return None, "Thiếu trường 'body' trong request."

    if isinstance(raw_body, dict):
        return raw_body, None

    if not isinstance(raw_body, str):
        return None, "Body phải là chuỗi JSON hợp lệ."

    if event.get("isBase64Encoded"):
        try:
            raw_body = base64.b64decode(raw_body).decode("utf-8")
        except Exception:
            return None, "Không thể giải mã body Base64 UTF-8."

    if not raw_body.strip():
        return None, "Body JSON không được rỗng."

    try:
        parsed = json.loads(raw_body)
    except json.JSONDecodeError:
        return None, "JSON không hợp lệ."

    if not isinstance(parsed, dict):
        return None, "Payload JSON phải là một object chứa 6 đặc trưng."

    return parsed, None


def _format_csv_value(value: float, is_integer: bool) -> str:
    if is_integer or float(value).is_integer():
        return str(int(round(value)))
    return f"{value:.6g}"


def validate_and_serialize(
    payload: dict[str, Any],
    schema: dict[str, Any],
) -> tuple[str | None, list[str]]:
    """Kiểm tra đủ/đúng 6 trường, miền giá trị và sắp xếp thành chuỗi CSV đúng thứ tự schema."""
    feature_specs = sorted(schema["features"], key=lambda item: item["position"])
    expected_fields = [spec["api_field"] for spec in feature_specs]
    expected_set = set(expected_fields)
    received_set = set(payload.keys())

    errors: list[str] = []
    missing_fields = [f for f in expected_fields if f not in received_set]
    if missing_fields:
        errors.append(f"Thiếu trường bắt buộc: {', '.join(missing_fields)}.")

    unexpected_fields = sorted(received_set - expected_set)
    if unexpected_fields:
        errors.append(f"Trường không hợp lệ: {', '.join(unexpected_fields)}.")

    ordered_cells: list[str] = []
    for spec in feature_specs:
        field = spec["api_field"]
        if field not in payload:
            continue

        raw_val = payload[field]
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            errors.append(f"Trường '{field}' phải là số hữu hạn.")
            continue

        num_val = float(raw_val)
        if not math.isfinite(num_val):
            errors.append(f"Trường '{field}' phải là số hữu hạn.")
            continue

        is_int_field = spec.get("type") == "integer"
        if is_int_field and not num_val.is_integer():
            errors.append(f"Trường '{field}' phải là số nguyên.")
            continue

        if "min_exclusive" in spec and not (num_val > spec["min_exclusive"]):
            errors.append(f"Trường '{field}' phải lớn hơn {spec['min_exclusive']}.")
            continue

        if "min_inclusive" in spec and num_val < spec["min_inclusive"]:
            errors.append(f"Trường '{field}' phải >= {spec['min_inclusive']}.")
            continue

        if "max_inclusive" in spec and num_val > spec["max_inclusive"]:
            errors.append(f"Trường '{field}' phải <= {spec['max_inclusive']}.")
            continue

        ordered_cells.append(_format_csv_value(num_val, is_integer=is_int_field))

    if errors:
        return None, errors

    return ",".join(ordered_cells), []


def lambda_handler(
    event: dict[str, Any],
    context: Any = None,
    *,
    runtime_client: Any = None,
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Entrypoint AWS Lambda cho route POST /predict (HTTP API payload v2.0)."""
    event = event if isinstance(event, dict) else {}
    request_id = _extract_request_id(event, context)
    model_version = os.environ.get("MODEL_VERSION", "unknown")
    endpoint_name = os.environ.get("ENDPOINT_NAME", "").strip()

    active_schema = schema or _load_schema()
    currency = active_schema.get("dataset", {}).get("currency", "USD")

    payload, parse_error = _parse_event_body(event)
    if parse_error is not None or payload is None:
        logger.info(
            json.dumps(
                {
                    "event": "predict_validation_failed",
                    "request_id": request_id,
                    "model_version": model_version,
                    "status_code": 400,
                    "reason": parse_error,
                },
                ensure_ascii=False,
            )
        )
        return _json_response(
            400,
            {
                "error": "Invalid request payload",
                "details": [parse_error or "Invalid JSON body."],
                "request_id": request_id,
            },
        )

    csv_row, validation_errors = validate_and_serialize(payload, active_schema)
    if validation_errors or csv_row is None:
        logger.info(
            json.dumps(
                {
                    "event": "predict_validation_failed",
                    "request_id": request_id,
                    "model_version": model_version,
                    "status_code": 400,
                    "error_count": len(validation_errors),
                },
                ensure_ascii=False,
            )
        )
        return _json_response(
            400,
            {
                "error": "Invalid request payload",
                "details": validation_errors,
                "request_id": request_id,
            },
        )

    if not endpoint_name:
        logger.error(
            json.dumps(
                {
                    "event": "predict_endpoint_not_configured",
                    "request_id": request_id,
                    "model_version": model_version,
                    "status_code": 503,
                },
                ensure_ascii=False,
            )
        )
        return _json_response(
            503,
            {
                "error": "Prediction service unavailable",
                "request_id": request_id,
            },
        )

    client = runtime_client or _get_runtime_client()
    started = time.perf_counter()
    try:
        response = client.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType="text/csv",
            Accept="text/csv",
            Body=csv_row.encode("utf-8"),
        )
        raw_text = response["Body"].read().decode("utf-8").strip()
        first_value = raw_text.splitlines()[0].split(",")[0].strip()
        raw_price = float(first_value)
        if not math.isfinite(raw_price):
            raise ValueError("Non-finite prediction returned by model.")
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        error_code = getattr(exc, "response", {}).get("Error", {}).get("Code", type(exc).__name__)
        logger.error(
            json.dumps(
                {
                    "event": "predict_endpoint_error",
                    "request_id": request_id,
                    "model_version": model_version,
                    "endpoint_name": endpoint_name,
                    "status_code": 503,
                    "endpoint_invoke_ms": elapsed_ms,
                    "error_code": str(error_code),
                },
                ensure_ascii=False,
            )
        )
        return _json_response(
            503,
            {
                "error": "Prediction service unavailable",
                "request_id": request_id,
            },
        )

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    predicted_price = round(raw_price, 2)

    logger.info(
        json.dumps(
            {
                "event": "predict_succeeded",
                "request_id": request_id,
                "model_version": model_version,
                "endpoint_name": endpoint_name,
                "status_code": 200,
                "endpoint_invoke_ms": elapsed_ms,
                "predicted_price": predicted_price,
            },
            ensure_ascii=False,
        )
    )

    return _json_response(
        200,
        {
            "predicted_price": predicted_price,
            "currency": currency,
            "request_id": request_id,
        },
    )
