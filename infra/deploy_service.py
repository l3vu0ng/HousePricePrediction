"""Tự động hóa dựng lại, kiểm tra trạng thái và thu hồi dịch vụ dự đoán giá nhà từ Git (Tuần 3 · Buổi 3.2).

Hỗ trợ hai phần tách biệt theo đúng mục 6 và mục 7 của kế hoạch:
1. Tầng API & Lambda (`deploy-api` / `teardown-api`):
   - Ưu tiên triển khai bằng AWS CloudFormation (`infra/serving_api_cfn.yaml`), nhận ARN `LabRole` có sẵn.
   - Bật API Gateway HTTP API Access Logs với định dạng JSON chứa `request_id` (`$context.requestId`)
     đồng bộ với Lambda structured log và HTTP response.
   - Nếu AWS Learner Lab chặn quyền CloudFormation, tự động chuyển sang nhánh SDK (`boto3`) tương đương
     và ghi rõ chế độ triển khai (`cloudformation` hoặc `sdk_fallback`).
2. Tầng SageMaker Real-Time Endpoint (`deploy-endpoint` / `teardown-endpoint`):
   - Kiểm tra tên, Region, `LabRole`, URI artifact `model.tar.gz`, loại máy (`ml.m5.large`) và tag trước khi chạy.
   - Chờ `InService` khi dựng và xử lý thu hồi idempotent (an toàn ngay cả khi endpoint đã bị xóa trước đó).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from typing import Any
import zipfile


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from api_client import build_lambda_invoke_source_arn, build_predict_url  # noqa: E402


DEFAULT_PARAMS_PATH = Path(__file__).resolve().parent / "params.week3.json"
DEFAULT_CFN_TEMPLATE_PATH = Path(__file__).resolve().parent / "serving_api_cfn.yaml"

ACCESS_LOG_FORMAT = (
    '{"request_id":"$context.requestId",'
    '"request_time":"$context.requestTime",'
    '"http_method":"$context.httpMethod",'
    '"route_key":"$context.routeKey",'
    '"status":"$context.status",'
    '"response_latency_ms":"$context.responseLatency",'
    '"integration_status":"$context.integrationStatus",'
    '"integration_latency_ms":"$context.integrationLatency",'
    '"integration_error":"$context.integrationErrorMessage",'
    '"authorizer_error":"$context.authorizer.error",'
    '"error_message":"$context.error.message",'
    '"source_ip":"$context.identity.sourceIp"}'
)

REQUIRED_PARAM_KEYS = (
    "region",
    "bucket",
    "role_arn",
    "model_version",
    "model_artifact_uri",
    "container_image_uri",
    "endpoint_name",
    "instance_type",
    "instance_count",
    "lambda_function_name",
    "api_name",
    "stage_name",
    "route_key",
    "access_log_group_name",
    "stack_name",
    "tags",
)


def load_params(params_path: str | Path = DEFAULT_PARAMS_PATH) -> dict[str, Any]:
    """Đọc và kiểm tra tính hợp lệ của tệp tham số triển khai."""
    with Path(params_path).open("r", encoding="utf-8") as handle:
        params = json.load(handle)

    missing = [key for key in REQUIRED_PARAM_KEYS if key not in params]
    if missing:
        raise ValueError(f"Thiếu khóa bắt buộc trong tệp tham số: {missing}")

    if not str(params["model_artifact_uri"]).startswith("s3://") or not str(
        params["model_artifact_uri"]
    ).endswith("model.tar.gz"):
        raise ValueError("model_artifact_uri phải là URI S3 trỏ tới tệp model.tar.gz.")

    if not isinstance(params["tags"], dict) or "Project" not in params["tags"] or "Owner" not in params["tags"]:
        raise ValueError("tags phải chứa đầy đủ khóa 'Project' và 'Owner'.")

    if int(params["instance_count"]) < 1:
        raise ValueError("instance_count phải >= 1.")

    return params


def resolve_role_arn(params: dict[str, Any], account_id: str) -> str:
    """Thay thế placeholder <ACCOUNT_ID> bằng Account ID thực tế của phiên Lab."""
    raw = str(params["role_arn"]).strip()
    if "<ACCOUNT_ID>" in raw:
        return raw.replace("<ACCOUNT_ID>", account_id)
    if not raw.startswith("arn:aws:iam::"):
        raise ValueError(f"role_arn không hợp lệ: {raw}")
    return raw


def tags_to_aws_list(tags: dict[str, str]) -> list[dict[str, str]]:
    return [{"Key": str(k), "Value": str(v)} for k, v in tags.items()]


def build_lambda_zip_bytes(
    handler_path: str | Path | None = None,
    schema_path: str | Path | None = None,
) -> tuple[bytes, str]:
    """Đóng gói ZIP Lambda trực tiếp từ mã nguồn Git (handler.py + feature_schema.json)."""
    h_path = Path(handler_path) if handler_path else SRC_DIR / "lambda_predict" / "handler.py"
    s_path = Path(schema_path) if schema_path else SRC_DIR / "feature_schema.json"
    if not h_path.exists():
        raise FileNotFoundError(f"Không tìm thấy handler Lambda: {h_path}")
    if not s_path.exists():
        raise FileNotFoundError(f"Không tìm thấy feature_schema.json: {s_path}")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("handler.py", h_path.read_text(encoding="utf-8"))
        zf.writestr("feature_schema.json", s_path.read_text(encoding="utf-8"))
    payload = buf.getvalue()
    sha256 = hashlib.sha256(payload).hexdigest()
    return payload, sha256


def build_cfn_parameters(
    params: dict[str, Any],
    *,
    role_arn: str,
    lambda_code_bucket: str,
    lambda_code_key: str,
) -> list[dict[str, str]]:
    """Dựng danh sách Parameter truyền vào CloudFormation CreateStack / UpdateStack."""
    mapping = {
        "ProjectTag": str(params["tags"]["Project"]),
        "OwnerTag": str(params["tags"]["Owner"]),
        "LabRoleArn": role_arn,
        "LambdaFunctionName": str(params["lambda_function_name"]),
        "LambdaCodeBucket": lambda_code_bucket,
        "LambdaCodeKey": lambda_code_key,
        "EndpointName": str(params["endpoint_name"]),
        "ModelVersion": str(params["model_version"]),
        "ApiName": str(params["api_name"]),
        "StageName": str(params["stage_name"]),
        "AccessLogGroupName": str(params["access_log_group_name"]),
    }
    return [{"ParameterKey": k, "ParameterValue": v} for k, v in mapping.items()]


def _ensure_access_log_group(
    logs_client: Any,
    *,
    log_group_name: str,
    tags: dict[str, str],
    retention_days: int = 14,
) -> None:
    from botocore.exceptions import ClientError

    try:
        logs_client.create_log_group(logGroupName=log_group_name, tags=tags)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") != "ResourceAlreadyExistsException":
            raise
    try:
        logs_client.put_retention_policy(logGroupName=log_group_name, retentionInDays=retention_days)
    except ClientError:
        pass


def _deploy_api_via_sdk(
    session: Any,
    params: dict[str, Any],
    *,
    account_id: str,
    role_arn: str,
    zip_bytes: bytes,
    fallback_reason: str | None = None,
) -> dict[str, Any]:
    """Triển khai Lambda + HTTP API (AWS_IAM) + Access Logs trực tiếp bằng boto3."""
    from botocore.exceptions import ClientError

    region = str(params["region"])
    tags_dict = {str(k): str(v) for k, v in params["tags"].items()}
    lambda_name = str(params["lambda_function_name"])
    api_name = str(params["api_name"])
    stage_name = str(params["stage_name"])
    route_key = str(params["route_key"])
    log_group_name = str(params["access_log_group_name"])

    lambda_client = session.client("lambda", region_name=region)
    apigw = session.client("apigatewayv2", region_name=region)
    logs_client = session.client("logs", region_name=region)

    _ensure_access_log_group(logs_client, log_group_name=log_group_name, tags=tags_dict)

    env_vars = {
        "ENDPOINT_NAME": str(params["endpoint_name"]),
        "MODEL_VERSION": str(params["model_version"]),
    }
    try:
        lambda_client.get_function(FunctionName=lambda_name)
        lambda_client.update_function_code(FunctionName=lambda_name, ZipFile=zip_bytes)
        lambda_client.get_waiter("function_updated_v2").wait(FunctionName=lambda_name)
        lambda_client.update_function_configuration(
            FunctionName=lambda_name,
            Role=role_arn,
            Handler="handler.lambda_handler",
            Runtime="python3.10",
            Timeout=15,
            MemorySize=256,
            Environment={"Variables": env_vars},
        )
        lambda_client.get_waiter("function_updated_v2").wait(FunctionName=lambda_name)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") != "ResourceNotFoundException":
            raise
        lambda_client.create_function(
            FunctionName=lambda_name,
            Runtime="python3.10",
            Role=role_arn,
            Handler="handler.lambda_handler",
            Code={"ZipFile": zip_bytes},
            Description="HousePricePrediction Week 3 Lambda handler (POST /predict -> SageMaker)",
            Timeout=15,
            MemorySize=256,
            Environment={"Variables": env_vars},
            Tags=tags_dict,
        )
        lambda_client.get_waiter("function_active_v2").wait(FunctionName=lambda_name)

    lambda_arn = lambda_client.get_function_configuration(FunctionName=lambda_name)["FunctionArn"]

    # Xóa API cũ trùng tên (nếu có) để giữ idempotent
    for item in apigw.get_apis().get("Items", []):
        if item.get("Name") == api_name:
            apigw.delete_api(ApiId=item["ApiId"])

    api_resp = apigw.create_api(
        Name=api_name,
        ProtocolType="HTTP",
        Description="HousePricePrediction Week 3 HTTP API (AWS_IAM) with Access Logs",
        Tags=tags_dict,
    )
    api_id = api_resp["ApiId"]
    api_endpoint = api_resp["ApiEndpoint"]

    integration_resp = apigw.create_integration(
        ApiId=api_id,
        IntegrationType="AWS_PROXY",
        IntegrationUri=lambda_arn,
        IntegrationMethod="POST",
        PayloadFormatVersion="2.0",
        TimeoutInMillis=15000,
    )
    integration_id = integration_resp["IntegrationId"]

    route_resp = apigw.create_route(
        ApiId=api_id,
        RouteKey=route_key,
        AuthorizationType="AWS_IAM",
        Target=f"integrations/{integration_id}",
    )

    log_group_arn = f"arn:aws:logs:{region}:{account_id}:log-group:{log_group_name}"
    apigw.create_stage(
        ApiId=api_id,
        StageName=stage_name,
        AutoDeploy=True,
        AccessLogSettings={
            "DestinationArn": log_group_arn,
            "Format": ACCESS_LOG_FORMAT,
        },
        Tags=tags_dict,
    )

    statement_id = f"apigw-invoke-{api_id}"
    source_arn = build_lambda_invoke_source_arn(
        region=region,
        account_id=account_id,
        api_id=api_id,
        stage_name=stage_name,
        http_method="POST",
        route_path="/predict",
    )
    try:
        lambda_client.remove_permission(FunctionName=lambda_name, StatementId=statement_id)
    except ClientError:
        pass
    lambda_client.add_permission(
        FunctionName=lambda_name,
        StatementId=statement_id,
        Action="lambda:InvokeFunction",
        Principal="apigateway.amazonaws.com",
        SourceArn=source_arn,
    )

    invoke_url = build_predict_url(api_endpoint, stage_name, "/predict")
    return {
        "deploy_mode": "sdk_fallback" if fallback_reason else "sdk",
        "fallback_reason": fallback_reason,
        "account_id": account_id,
        "region": region,
        "stack_name": None,
        "api_id": api_id,
        "api_name": api_name,
        "api_endpoint": api_endpoint,
        "invoke_url": invoke_url,
        "route_id": route_resp["RouteId"],
        "route_key": route_key,
        "authorization_type": route_resp["AuthorizationType"],
        "lambda_function_name": lambda_name,
        "lambda_function_arn": lambda_arn,
        "access_log_group_name": log_group_name,
        "deployed_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def deploy_api_stack(
    params: dict[str, Any],
    *,
    session: Any = None,
    prefer_cfn: bool = True,
    template_path: str | Path = DEFAULT_CFN_TEMPLATE_PATH,
) -> dict[str, Any]:
    """Dựng tầng Lambda + HTTP API + Access Logs từ Git (ưu tiên CloudFormation, dự phòng SDK)."""
    import boto3
    from botocore.exceptions import ClientError

    region = str(params["region"])
    boto_session = session or boto3.Session(region_name=region)
    sts = boto_session.client("sts", region_name=region)
    account_id = sts.get_caller_identity()["Account"]
    role_arn = resolve_role_arn(params, account_id)

    zip_bytes, zip_sha256 = build_lambda_zip_bytes()
    bucket = str(params["bucket"])
    s3_key = f"infra/lambda/{params['lambda_function_name']}-{zip_sha256[:12]}.zip"
    s3 = boto_session.client("s3", region_name=region)
    s3.put_object(Bucket=bucket, Key=s3_key, Body=zip_bytes, ContentType="application/zip")

    if not prefer_cfn:
        res = _deploy_api_via_sdk(
            boto_session, params, account_id=account_id, role_arn=role_arn, zip_bytes=zip_bytes
        )
        res["lambda_zip_s3_uri"] = f"s3://{bucket}/{s3_key}"
        res["lambda_zip_sha256"] = zip_sha256
        return res

    cfn = boto_session.client("cloudformation", region_name=region)
    stack_name = str(params["stack_name"])
    template_body = Path(template_path).read_text(encoding="utf-8")
    cfn_params = build_cfn_parameters(
        params,
        role_arn=role_arn,
        lambda_code_bucket=bucket,
        lambda_code_key=s3_key,
    )
    cfn_tags = tags_to_aws_list(params["tags"])

    # Nếu stack cũ đang ở ROLLBACK_COMPLETE thì xóa trước
    stack_exists = False
    try:
        desc = cfn.describe_stacks(StackName=stack_name)["Stacks"][0]
        if desc["StackStatus"] == "ROLLBACK_COMPLETE":
            cfn.delete_stack(StackName=stack_name)
            cfn.get_waiter("stack_delete_complete").wait(StackName=stack_name)
        else:
            stack_exists = True
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        msg = exc.response.get("Error", {}).get("Message", "")
        if "AccessDenied" in code or "not authorized" in msg.lower():
            res = _deploy_api_via_sdk(
                boto_session,
                params,
                account_id=account_id,
                role_arn=role_arn,
                zip_bytes=zip_bytes,
                fallback_reason=f"CloudFormation describe_stacks denied: {code}: {msg}",
            )
            res["lambda_zip_s3_uri"] = f"s3://{bucket}/{s3_key}"
            res["lambda_zip_sha256"] = zip_sha256
            return res

    try:
        if stack_exists:
            try:
                cfn.update_stack(
                    StackName=stack_name,
                    TemplateBody=template_body,
                    Parameters=cfn_params,
                    Tags=cfn_tags,
                )
                cfn.get_waiter("stack_update_complete").wait(StackName=stack_name)
            except ClientError as upd_err:
                if "No updates are to be performed" not in str(upd_err):
                    raise
        else:
            cfn.create_stack(
                StackName=stack_name,
                TemplateBody=template_body,
                Parameters=cfn_params,
                Tags=cfn_tags,
            )
            cfn.get_waiter("stack_create_complete").wait(StackName=stack_name)

        stack = cfn.describe_stacks(StackName=stack_name)["Stacks"][0]
        outputs = {o["OutputKey"]: o["OutputValue"] for o in stack.get("Outputs", [])}
        return {
            "deploy_mode": "cloudformation",
            "fallback_reason": None,
            "account_id": account_id,
            "region": region,
            "stack_name": stack_name,
            "stack_id": stack["StackId"],
            "stack_status": stack["StackStatus"],
            "api_id": outputs["ApiId"],
            "api_name": str(params["api_name"]),
            "api_endpoint": outputs["ApiEndpoint"],
            "invoke_url": outputs["InvokeUrl"],
            "route_key": str(params["route_key"]),
            "authorization_type": "AWS_IAM",
            "lambda_function_name": str(params["lambda_function_name"]),
            "lambda_function_arn": outputs["LambdaFunctionArn"],
            "access_log_group_name": outputs["AccessLogGroupName"],
            "lambda_zip_s3_uri": f"s3://{bucket}/{s3_key}",
            "lambda_zip_sha256": zip_sha256,
            "deployed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as exc:
        # Dọn stack lỗi nếu có rồi chuyển sang nhánh SDK dự phòng
        try:
            cfn.delete_stack(StackName=stack_name)
            cfn.get_waiter("stack_delete_complete").wait(StackName=stack_name)
        except Exception:
            pass
        res = _deploy_api_via_sdk(
            boto_session,
            params,
            account_id=account_id,
            role_arn=role_arn,
            zip_bytes=zip_bytes,
            fallback_reason=f"CloudFormation failed ({type(exc).__name__}): {exc}",
        )
        res["lambda_zip_s3_uri"] = f"s3://{bucket}/{s3_key}"
        res["lambda_zip_sha256"] = zip_sha256
        return res


def build_hosting_resource_names(
    endpoint_name: str,
    timestamp: str | None = None,
) -> tuple[str, str]:
    """Sinh tên SageMaker Model và EndpointConfig khớp endpoint (giới hạn <= 63 ký tự)."""
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    base = endpoint_name.replace("-endpoint", "").strip("-")[:38] or "hpp-hosting"
    return f"{base}-model-{ts}", f"{base}-cfg-{ts}"


def deploy_endpoint(
    params: dict[str, Any],
    *,
    session: Any = None,
    poll_seconds: int = 15,
    timeout_seconds: int = 900,
) -> dict[str, Any]:
    """Tạo SageMaker Model -> EndpointConfig (ml.m5.large) -> Endpoint và chờ InService."""
    import boto3
    from botocore.exceptions import ClientError

    region = str(params["region"])
    boto_session = session or boto3.Session(region_name=region)
    sts = boto_session.client("sts", region_name=region)
    sm = boto_session.client("sagemaker", region_name=region)

    account_id = sts.get_caller_identity()["Account"]
    role_arn = resolve_role_arn(params, account_id)
    tags_list = tags_to_aws_list(params["tags"])
    endpoint_name = str(params["endpoint_name"])
    instance_type = str(params["instance_type"])
    instance_count = int(params["instance_count"])

    # Nếu endpoint đã tồn tại ở trạng thái InService, tái sử dụng và trả về thông tin
    try:
        existing = sm.describe_endpoint(EndpointName=endpoint_name)
        if existing["EndpointStatus"] == "InService":
            cfg = sm.describe_endpoint_config(EndpointConfigName=existing["EndpointConfigName"])
            variant = cfg["ProductionVariants"][0]
            return {
                "reused_existing": True,
                "account_id": account_id,
                "region": region,
                "endpoint_name": endpoint_name,
                "endpoint_arn": existing["EndpointArn"],
                "endpoint_status": existing["EndpointStatus"],
                "endpoint_config_name": existing["EndpointConfigName"],
                "model_name": variant["ModelName"],
                "instance_type": variant["InstanceType"],
                "instance_count": variant["InitialInstanceCount"],
                "model_artifact_uri": str(params["model_artifact_uri"]),
                "inservice_at_utc": datetime.now(timezone.utc).isoformat(),
            }
    except ClientError:
        pass

    model_name, config_name = build_hosting_resource_names(endpoint_name)
    created_at = datetime.now(timezone.utc)

    sm.create_model(
        ModelName=model_name,
        PrimaryContainer={
            "Image": str(params["container_image_uri"]),
            "ModelDataUrl": str(params["model_artifact_uri"]),
        },
        ExecutionRoleArn=role_arn,
        Tags=tags_list,
    )

    sm.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": model_name,
                "InitialInstanceCount": instance_count,
                "InstanceType": instance_type,
                "InitialVariantWeight": 1.0,
            }
        ],
        Tags=tags_list,
    )

    ep_resp = sm.create_endpoint(
        EndpointName=endpoint_name,
        EndpointConfigName=config_name,
        Tags=tags_list,
    )

    deadline = time.monotonic() + timeout_seconds
    status = "Creating"
    desc: dict[str, Any] = {}
    while time.monotonic() < deadline:
        desc = sm.describe_endpoint(EndpointName=endpoint_name)
        status = desc["EndpointStatus"]
        if status == "InService":
            break
        if status == "Failed":
            reason = desc.get("FailureReason", "Unknown FailureReason")
            raise RuntimeError(f"Tạo endpoint {endpoint_name} thất bại: {reason}")
        time.sleep(poll_seconds)

    if status != "InService":
        raise TimeoutError(f"Quá thời gian chờ endpoint {endpoint_name} đạt InService (status={status}).")

    inservice_at = datetime.now(timezone.utc)
    return {
        "reused_existing": False,
        "account_id": account_id,
        "region": region,
        "endpoint_name": endpoint_name,
        "endpoint_arn": ep_resp["EndpointArn"],
        "endpoint_status": status,
        "endpoint_config_name": config_name,
        "model_name": model_name,
        "instance_type": instance_type,
        "instance_count": instance_count,
        "model_artifact_uri": str(params["model_artifact_uri"]),
        "created_at_utc": created_at.isoformat(),
        "inservice_at_utc": inservice_at.isoformat(),
        "deploy_duration_seconds": round((inservice_at - created_at).total_seconds(), 1),
    }


def teardown_endpoint(
    params: dict[str, Any],
    *,
    session: Any = None,
    endpoint_config_name: str | None = None,
    model_name: str | None = None,
    poll_seconds: int = 10,
    timeout_seconds: int = 300,
) -> dict[str, Any]:
    """Xóa SageMaker Endpoint -> EndpointConfig -> Model một cách idempotent, giữ nguyên S3 artifact."""
    import boto3
    from botocore.exceptions import ClientError

    region = str(params["region"])
    boto_session = session or boto3.Session(region_name=region)
    sm = boto_session.client("sagemaker", region_name=region)
    endpoint_name = str(params["endpoint_name"])

    discovered_cfg = endpoint_config_name
    discovered_model = model_name
    delete_requested_at = datetime.now(timezone.utc)
    endpoint_existed = False

    try:
        desc = sm.describe_endpoint(EndpointName=endpoint_name)
        endpoint_existed = True
        if not discovered_cfg:
            discovered_cfg = desc.get("EndpointConfigName")
        if discovered_cfg and not discovered_model:
            try:
                cfg_desc = sm.describe_endpoint_config(EndpointConfigName=discovered_cfg)
                variants = cfg_desc.get("ProductionVariants", [])
                if variants:
                    discovered_model = variants[0].get("ModelName")
            except ClientError:
                pass
        sm.delete_endpoint(EndpointName=endpoint_name)
    except ClientError as exc:
        msg = str(exc)
        if "Could not find endpoint" not in msg and exc.response.get("Error", {}).get("Code") != "ValidationException":
            raise

    deadline = time.monotonic() + timeout_seconds
    remaining: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        remaining = sm.list_endpoints(NameContains=endpoint_name).get("Endpoints", [])
        if not remaining:
            break
        time.sleep(poll_seconds)

    if remaining:
        raise TimeoutError(f"Endpoint {endpoint_name} vẫn chưa xóa xong: {remaining}")

    deleted_config = False
    if discovered_cfg:
        try:
            sm.delete_endpoint_config(EndpointConfigName=discovered_cfg)
            deleted_config = True
        except ClientError:
            pass

    deleted_model = False
    if discovered_model:
        try:
            sm.delete_model(ModelName=discovered_model)
            deleted_model = True
        except ClientError:
            pass

    verified_at = datetime.now(timezone.utc)
    return {
        "region": region,
        "endpoint_name": endpoint_name,
        "endpoint_existed": endpoint_existed,
        "delete_requested_at_utc": delete_requested_at.isoformat(),
        "verified_deleted_at_utc": verified_at.isoformat(),
        "remaining_endpoints": remaining,
        "deleted_endpoint_config": discovered_cfg if deleted_config else None,
        "deleted_model": discovered_model if deleted_model else None,
        "s3_artifact_preserved": str(params["model_artifact_uri"]),
    }


def teardown_api_stack(
    params: dict[str, Any],
    *,
    session: Any = None,
) -> dict[str, Any]:
    """Thu hồi CloudFormation stack (nếu có) và/hoặc HTTP API + Lambda tạm, giữ lại CloudWatch logs."""
    import boto3
    from botocore.exceptions import ClientError

    region = str(params["region"])
    boto_session = session or boto3.Session(region_name=region)
    cfn = boto_session.client("cloudformation", region_name=region)
    apigw = boto_session.client("apigatewayv2", region_name=region)
    lambda_client = boto_session.client("lambda", region_name=region)

    stack_name = str(params["stack_name"])
    api_name = str(params["api_name"])
    lambda_name = str(params["lambda_function_name"])

    deleted_stack = False
    try:
        stacks = cfn.describe_stacks(StackName=stack_name).get("Stacks", [])
        if stacks and stacks[0]["StackStatus"] != "DELETE_COMPLETE":
            cfn.delete_stack(StackName=stack_name)
            cfn.get_waiter("stack_delete_complete").wait(StackName=stack_name)
            deleted_stack = True
    except ClientError:
        pass

    deleted_apis: list[str] = []
    for item in apigw.get_apis().get("Items", []):
        if item.get("Name") == api_name:
            apigw.delete_api(ApiId=item["ApiId"])
            deleted_apis.append(item["ApiId"])

    deleted_lambda = False
    try:
        lambda_client.delete_function(FunctionName=lambda_name)
        deleted_lambda = True
    except ClientError:
        pass

    return {
        "region": region,
        "deleted_stack": stack_name if deleted_stack else None,
        "deleted_apis": deleted_apis,
        "deleted_lambda": lambda_name if deleted_lambda else None,
        "access_log_group_retained": str(params["access_log_group_name"]),
        "cleaned_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def get_service_status(
    params: dict[str, Any],
    *,
    session: Any = None,
) -> dict[str, Any]:
    """Kiểm kê trạng thái hiện thời của Endpoint, HTTP API, Lambda, CloudFormation và Access Log Group."""
    import boto3
    from botocore.exceptions import ClientError

    region = str(params["region"])
    boto_session = session or boto3.Session(region_name=region)
    account_id = boto_session.client("sts", region_name=region).get_caller_identity()["Account"]
    sm = boto_session.client("sagemaker", region_name=region)
    apigw = boto_session.client("apigatewayv2", region_name=region)
    lambda_client = boto_session.client("lambda", region_name=region)
    cfn = boto_session.client("cloudformation", region_name=region)
    logs_client = boto_session.client("logs", region_name=region)

    endpoints = [
        {"name": e["EndpointName"], "status": e["EndpointStatus"]}
        for e in sm.list_endpoints(NameContains=str(params["endpoint_name"])).get("Endpoints", [])
    ]
    apis = [
        {"api_id": a["ApiId"], "name": a["Name"], "endpoint": a.get("ApiEndpoint")}
        for a in apigw.get_apis().get("Items", [])
        if a.get("Name") == str(params["api_name"])
    ]

    lambda_state = None
    try:
        l_cfg = lambda_client.get_function_configuration(FunctionName=str(params["lambda_function_name"]))
        lambda_state = {"name": l_cfg["FunctionName"], "state": l_cfg["State"], "arn": l_cfg["FunctionArn"]}
    except ClientError:
        pass

    stack_state = None
    try:
        st = cfn.describe_stacks(StackName=str(params["stack_name"]))["Stacks"][0]
        stack_state = {"name": st["StackName"], "status": st["StackStatus"]}
    except ClientError:
        pass

    log_groups = [
        g["logGroupName"]
        for g in logs_client.describe_log_groups(
            logGroupNamePrefix=str(params["access_log_group_name"])
        ).get("logGroups", [])
    ]

    return {
        "account_id": account_id,
        "region": region,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "endpoints": endpoints,
        "apis": apis,
        "lambda": lambda_state,
        "cloudformation_stack": stack_state,
        "access_log_groups": log_groups,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CLI dựng lại và thu hồi dịch vụ HousePricePrediction từ Git (Tuần 3)."
    )
    parser.add_argument(
        "--params",
        default=str(DEFAULT_PARAMS_PATH),
        help="Đường dẫn tới tệp tham số JSON (mặc định: infra/params.week3.json).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_deploy_api = subparsers.add_parser("deploy-api", help="Dựng Lambda + HTTP API + Access Logs.")
    p_deploy_api.add_argument(
        "--sdk-only",
        action="store_true",
        help="Bỏ qua CloudFormation và triển khai trực tiếp bằng boto3 SDK.",
    )
    subparsers.add_parser("deploy-endpoint", help="Tạo SageMaker Model/Config/Endpoint (ml.m5.large).")
    subparsers.add_parser("teardown-endpoint", help="Xóa Endpoint, EndpointConfig và Model tạm.")
    subparsers.add_parser("teardown-api", help="Xóa CloudFormation stack / HTTP API / Lambda tạm.")
    subparsers.add_parser("status", help="Kiểm kê trạng thái tài nguyên hiện thời.")

    args = parser.parse_args(argv)
    params = load_params(args.params)

    if args.command == "deploy-api":
        result = deploy_api_stack(params, prefer_cfn=not args.sdk_only)
    elif args.command == "deploy-endpoint":
        result = deploy_endpoint(params)
    elif args.command == "teardown-endpoint":
        result = teardown_endpoint(params)
    elif args.command == "teardown-api":
        result = teardown_api_stack(params)
    elif args.command == "status":
        result = get_service_status(params)
    else:
        raise ValueError(f"Lệnh không hỗ trợ: {args.command}")

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
