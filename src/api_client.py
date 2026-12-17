"""Client gửi yêu cầu HTTP POST (có ký AWS SigV4 hoặc không ký) tới API Gateway HTTP API."""

from __future__ import annotations

import json
import time
from typing import Any
import urllib.error
import urllib.request


def build_predict_url(api_endpoint: str, stage_name: str, route_path: str = "/predict") -> str:
    base = api_endpoint.rstrip("/")
    stage = stage_name.strip("/")
    path = "/" + route_path.lstrip("/")
    if not stage or stage == "$default":
        return f"{base}{path}"
    return f"{base}/{stage}{path}"


def build_lambda_invoke_source_arn(
    *,
    region: str,
    account_id: str,
    api_id: str,
    stage_name: str,
    http_method: str = "POST",
    route_path: str = "/predict",
) -> str:
    """Tạo SourceArn giới hạn chặt cho Lambda resource policy theo API/stage/route."""
    clean_stage = stage_name.strip("/") or "$default"
    clean_path = "/" + route_path.lstrip("/")
    return f"arn:aws:execute-api:{region}:{account_id}:{api_id}/{clean_stage}/{http_method.upper()}{clean_path}"


def send_http_post(
    url: str,
    body_bytes: bytes,
    headers: dict[str, str],
    timeout_seconds: int = 20,
) -> dict[str, Any]:
    """Gửi HTTP POST bằng urllib chuẩn và trả về status, headers, body và độ trễ ms."""
    req = urllib.request.Request(url=url, data=body_bytes, headers=headers, method="POST")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
            status_code = int(resp.status)
            resp_headers = dict(resp.headers.items())
    except urllib.error.HTTPError as err:
        raw_body = err.read().decode("utf-8", errors="replace")
        status_code = int(err.code)
        resp_headers = dict(err.headers.items()) if err.headers else {}

    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    try:
        parsed_body: Any = json.loads(raw_body)
    except json.JSONDecodeError:
        parsed_body = raw_body

    return {
        "status_code": status_code,
        "latency_ms": latency_ms,
        "headers": resp_headers,
        "body_raw": raw_body,
        "body_json": parsed_body,
    }


def invoke_predict_api(
    url: str,
    payload: dict[str, Any] | str,
    *,
    sign_sigv4: bool = True,
    boto_session: Any = None,
    region: str = "us-east-1",
    timeout_seconds: int = 20,
) -> dict[str, Any]:
    """Gửi yêu cầu POST /predict có ký SigV4 (execute-api) hoặc không ký."""
    if isinstance(payload, str):
        body_bytes = payload.encode("utf-8")
    else:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    headers = {"Content-Type": "application/json"}
    if sign_sigv4:
        if boto_session is None:
            import boto3

            boto_session = boto3.Session(region_name=region)

        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        credentials = boto_session.get_credentials()
        if credentials is None:
            raise RuntimeError("Không tìm thấy AWS credentials để ký SigV4.")
        frozen = credentials.get_frozen_credentials()
        aws_req = AWSRequest(method="POST", url=url, data=body_bytes, headers=dict(headers))
        SigV4Auth(frozen, "execute-api", region).add_auth(aws_req)
        prepared = aws_req.prepare()
        headers = dict(prepared.headers)

    return send_http_post(url=url, body_bytes=body_bytes, headers=headers, timeout_seconds=timeout_seconds)
