"""Mô-đun đối soát tài nguyên và chi phí E06 theo Region và nhãn (Tuần 4 · Buổi 4.4).

Chỉ dùng thư viện chuẩn Python và boto3. Hỗ trợ:
1. Kiểm kê tài nguyên theo Region (SageMaker, CloudFormation, API Gateway v2, Lambda, EC2,
   CloudWatch Logs, S3 prefix) và kiểm kê theo nhãn `Project` / `Owner` qua Resource Groups
   Tagging API.
2. Truy vấn AWS Cost Explorer (`ce:GetCostAndUsage`) theo `REGION`/`SERVICE` và `TAG:Project`,
   tự động fallback gọn gàng nếu AWS Learner Lab từ chối quyền.
3. Ước tính chi phí từ mức sử dụng thực tế (tách thời gian chờ/deploy và thời gian kiểm thử
   của SageMaker endpoint) và đối soát với số dư Learner Lab đầu/cuối đợt.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
INFRA_DIR = REPO_ROOT / "infra"
DEFAULT_PARAMS_PATH = INFRA_DIR / "params.week4.json"

US_EAST_1_PRICING_USD: dict[str, float] = {
    "sagemaker_notebook_ml_t3_medium_per_hour": 0.05,
    "sagemaker_training_ml_m5_large_per_hour": 0.115,
    "sagemaker_hosting_ml_m5_large_per_hour": 0.115,
    "ebs_gp2_per_gb_month": 0.10,
    "s3_standard_per_gb_month": 0.023,
    "apigw_http_api_per_million_requests": 1.00,
    "lambda_per_million_requests": 0.20,
    "cw_logs_storage_per_gb_month": 0.03,
    "cw_logs_ingestion_per_gb": 0.50,
}

KNOWN_TRAINING_JOBS_W2: list[dict[str, Any]] = [
    {
        "job_name": "hpp-xgb-run-20261217-114009-d4",
        "instance_type": "ml.m5.large",
        "billable_time_seconds": 134,
    },
    {
        "job_name": "hpp-xgb-run-20261217-114009-d6",
        "instance_type": "ml.m5.large",
        "billable_time_seconds": 144,
    },
]
DEFAULT_TRAINING_BILLABLE_SECONDS = sum(
    int(item["billable_time_seconds"]) for item in KNOWN_TRAINING_JOBS_W2
)

KNOWN_S3_PREFIXES = ("raw", "processed", "models", "reports", "infra")


def _safe_error_record(service: str, exc: Exception) -> dict[str, str]:
    code = type(exc).__name__
    message = str(exc)
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        err = response.get("Error", {})
        if isinstance(err, dict):
            code = str(err.get("Code", code))
            message = str(err.get("Message", message))
    return {"service": service, "error_code": code, "error_message": message}


def _iso_or_none(value: Any) -> str | None:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _group_s3_objects_by_prefix(s3_client: Any, bucket_name: str) -> dict[str, Any]:
    prefix_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"object_count": 0, "total_bytes": 0}
    )
    total_objects = 0
    total_bytes = 0

    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket_name):
        for obj in page.get("Contents", []):
            key = str(obj.get("Key", ""))
            size = int(obj.get("Size", 0))
            top = key.split("/", 1)[0] if "/" in key else "other"
            group = f"{top}/" if top in KNOWN_S3_PREFIXES else "other/"
            prefix_stats[group]["object_count"] += 1
            prefix_stats[group]["total_bytes"] += size
            total_objects += 1
            total_bytes += size

    return {
        "bucket_name": bucket_name,
        "total_objects": total_objects,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 ** 2), 4),
        "total_gb": round(total_bytes / (1024 ** 3), 6),
        "by_prefix": dict(sorted(prefix_stats.items())),
    }


def _audit_tagged_resources(
    tagging_client: Any,
    *,
    project_tag: str,
    owner_tag: str,
) -> dict[str, Any]:
    tag_filters = [
        {"Key": "Project", "Values": [project_tag]},
        {"Key": "Owner", "Values": [owner_tag]},
    ]
    by_service: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total = 0
    pagination_token = ""

    while True:
        kwargs: dict[str, Any] = {"TagFilters": tag_filters, "ResourcesPerPage": 100}
        if pagination_token:
            kwargs["PaginationToken"] = pagination_token
        resp = tagging_client.get_resources(**kwargs)
        for item in resp.get("ResourceTagMappingList", []):
            arn = str(item.get("ResourceARN", ""))
            parts = arn.split(":")
            service = parts[2] if len(parts) > 2 else "unknown"
            tags = {str(t["Key"]): str(t["Value"]) for t in item.get("Tags", [])}
            by_service[service].append({"arn": arn, "tags": tags})
            total += 1
        pagination_token = str(resp.get("PaginationToken") or "")
        if not pagination_token:
            break

    return {
        "tag_filter": {"Project": project_tag, "Owner": owner_tag},
        "total_count": total,
        "by_service": dict(sorted(by_service.items())),
        "untagged_or_child_resources_note": (
            "S3 objects con, CloudWatch log streams và một số training job đã hoàn tất có thể "
            "không xuất hiện trong Resource Groups Tagging API; các tài nguyên này được đối chiếu "
            "trực tiếp theo tài nguyên cha (bucket, log group, SageMaker prefix hpp-)."
        ),
    }


def audit_region_resources(
    session: Any,
    *,
    region: str,
    project_tag: str = "HousePricePrediction",
    owner_tag: str = "24110391",
    bucket_name: str | None = None,
    name_prefix: str = "hpp-24110391",
) -> dict[str, Any]:
    """Kiểm kê tài nguyên dự án trong một Region AWS và đối chiếu nhãn Project/Owner."""
    errors: list[dict[str, str]] = []
    short_prefix = "hpp-"

    # 1. SageMaker
    endpoints: list[dict[str, Any]] = []
    total_region_endpoints = 0
    endpoint_configs: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []
    notebook_instances: list[dict[str, Any]] = []
    training_jobs: list[dict[str, Any]] = []
    try:
        sm = session.client("sagemaker", region_name=region)
        all_eps = sm.list_endpoints().get("Endpoints", [])
        total_region_endpoints = len(all_eps)
        for ep in all_eps:
            name = str(ep.get("EndpointName", ""))
            if name.startswith(name_prefix) or short_prefix in name:
                endpoints.append(
                    {
                        "name": name,
                        "status": ep.get("EndpointStatus"),
                        "creation_time_utc": _iso_or_none(ep.get("CreationTime")),
                    }
                )
        for cfg in sm.list_endpoint_configs(NameContains=short_prefix).get("EndpointConfigs", []):
            endpoint_configs.append(
                {
                    "name": cfg.get("EndpointConfigName"),
                    "creation_time_utc": _iso_or_none(cfg.get("CreationTime")),
                }
            )
        for mdl in sm.list_models(NameContains=short_prefix).get("Models", []):
            models.append(
                {
                    "name": mdl.get("ModelName"),
                    "creation_time_utc": _iso_or_none(mdl.get("CreationTime")),
                }
            )
        for nb in sm.list_notebook_instances().get("NotebookInstances", []):
            nb_name = str(nb.get("NotebookInstanceName", ""))
            record: dict[str, Any] = {
                "name": nb_name,
                "status": nb.get("NotebookInstanceStatus"),
                "instance_type": nb.get("InstanceType"),
                "volume_size_gb": None,
            }
            try:
                desc_nb = sm.describe_notebook_instance(NotebookInstanceName=nb_name)
                record["volume_size_gb"] = desc_nb.get("VolumeSizeInGB")
            except Exception as exc:
                errors.append(_safe_error_record(f"sagemaker.describe_notebook_instance:{nb_name}", exc))
            notebook_instances.append(record)
        for job in sm.list_training_jobs(NameContains=short_prefix).get("TrainingJobSummaries", []):
            job_name = str(job.get("TrainingJobName", ""))
            job_record: dict[str, Any] = {
                "job_name": job_name,
                "status": job.get("TrainingJobStatus"),
                "instance_type": None,
                "training_time_seconds": None,
                "billable_time_seconds": None,
                "creation_time_utc": _iso_or_none(job.get("CreationTime")),
                "training_end_time_utc": _iso_or_none(job.get("TrainingEndTime")),
            }
            try:
                desc_job = sm.describe_training_job(TrainingJobName=job_name)
                job_record["status"] = desc_job.get("TrainingJobStatus")
                job_record["instance_type"] = (
                    desc_job.get("ResourceConfig", {}).get("InstanceType")
                )
                job_record["training_time_seconds"] = desc_job.get("TrainingTimeInSeconds")
                job_record["billable_time_seconds"] = desc_job.get("BillableTimeInSeconds")
                job_record["creation_time_utc"] = _iso_or_none(desc_job.get("CreationTime"))
                job_record["training_end_time_utc"] = _iso_or_none(desc_job.get("TrainingEndTime"))
            except Exception as exc:
                errors.append(_safe_error_record(f"sagemaker.describe_training_job:{job_name}", exc))
            training_jobs.append(job_record)
    except Exception as exc:
        errors.append(_safe_error_record("sagemaker", exc))

    # 2. CloudFormation
    active_stacks: list[dict[str, Any]] = []
    try:
        cfn = session.client("cloudformation", region_name=region)
        for st in cfn.list_stacks().get("StackSummaries", []):
            st_name = str(st.get("StackName", ""))
            st_status = str(st.get("StackStatus", ""))
            if st_status != "DELETE_COMPLETE" and (
                st_name.startswith(name_prefix) or short_prefix in st_name
            ):
                active_stacks.append(
                    {
                        "name": st_name,
                        "status": st_status,
                        "creation_time_utc": _iso_or_none(st.get("CreationTime")),
                    }
                )
    except Exception as exc:
        errors.append(_safe_error_record("cloudformation", exc))

    # 3. API Gateway v2
    apis: list[dict[str, Any]] = []
    try:
        apigw = session.client("apigatewayv2", region_name=region)
        for api in apigw.get_apis().get("Items", []):
            api_name = str(api.get("Name", ""))
            if api_name.startswith(name_prefix) or short_prefix in api_name:
                apis.append(
                    {
                        "api_id": api.get("ApiId"),
                        "name": api_name,
                        "endpoint": api.get("ApiEndpoint"),
                    }
                )
    except Exception as exc:
        errors.append(_safe_error_record("apigatewayv2", exc))

    # 4. Lambda
    lambdas: list[dict[str, Any]] = []
    try:
        lam = session.client("lambda", region_name=region)
        for fn in lam.list_functions().get("Functions", []):
            fn_name = str(fn.get("FunctionName", ""))
            if fn_name.startswith(name_prefix) or short_prefix in fn_name:
                lambdas.append(
                    {
                        "name": fn_name,
                        "runtime": fn.get("Runtime"),
                        "memory_mb": fn.get("MemorySize"),
                    }
                )
    except Exception as exc:
        errors.append(_safe_error_record("lambda", exc))

    # 5. EC2 instances & EBS volumes
    ec2_instances: list[dict[str, Any]] = []
    ebs_volumes: list[dict[str, Any]] = []
    try:
        ec2 = session.client("ec2", region_name=region)
        for res in ec2.describe_instances().get("Reservations", []):
            for inst in res.get("Instances", []):
                state = inst.get("State", {}).get("Name")
                if state != "terminated":
                    ec2_instances.append(
                        {
                            "instance_id": inst.get("InstanceId"),
                            "instance_type": inst.get("InstanceType"),
                            "state": state,
                        }
                    )
        for vol in ec2.describe_volumes().get("Volumes", []):
            state = vol.get("State")
            if state != "deleted":
                ebs_volumes.append(
                    {
                        "volume_id": vol.get("VolumeId"),
                        "size_gb": vol.get("Size"),
                        "volume_type": vol.get("VolumeType"),
                        "state": state,
                    }
                )
    except Exception as exc:
        errors.append(_safe_error_record("ec2", exc))

    # 6. CloudWatch Logs
    log_groups: list[dict[str, Any]] = []
    seen_log_groups: set[str] = set()
    try:
        logs_client = session.client("logs", region_name=region)
        for prefix in ("/aws/apigateway/hpp-", "/aws/lambda/hpp-", "/aws/sagemaker/"):
            for grp in logs_client.describe_log_groups(logGroupNamePrefix=prefix).get("logGroups", []):
                gname = str(grp.get("logGroupName", ""))
                if gname in seen_log_groups:
                    continue
                seen_log_groups.add(gname)
                log_groups.append(
                    {
                        "name": gname,
                        "stored_bytes": int(grp.get("storedBytes", 0)),
                        "retention_days": grp.get("retentionInDays"),
                    }
                )
    except Exception as exc:
        errors.append(_safe_error_record("logs", exc))

    # 7. S3 (chỉ kiểm kê bucket ở đúng Region của nó)
    s3_summary: dict[str, Any] | None = None
    if bucket_name:
        try:
            s3 = session.client("s3", region_name=region)
            s3_summary = _group_s3_objects_by_prefix(s3, bucket_name)
        except Exception as exc:
            errors.append(_safe_error_record(f"s3:{bucket_name}", exc))

    # 8. Resource Groups Tagging API
    tagged_resources: dict[str, Any] = {
        "tag_filter": {"Project": project_tag, "Owner": owner_tag},
        "total_count": 0,
        "by_service": {},
        "untagged_or_child_resources_note": (
            "Không đọc được Resource Groups Tagging API hoặc chưa có tài nguyên gắn đủ hai nhãn."
        ),
    }
    try:
        tagging = session.client("resourcegroupstaggingapi", region_name=region)
        tagged_resources = _audit_tagged_resources(
            tagging, project_tag=project_tag, owner_tag=owner_tag
        )
    except Exception as exc:
        errors.append(_safe_error_record("resourcegroupstaggingapi", exc))

    is_clean_serving = (
        len(endpoints) == 0
        and len(endpoint_configs) == 0
        and len(models) == 0
        and len(apis) == 0
        and len(lambdas) == 0
        and len(active_stacks) == 0
        and len(ec2_instances) == 0
    )

    return {
        "region": region,
        "total_region_endpoints": total_region_endpoints,
        "sagemaker": {
            "endpoints": endpoints,
            "endpoint_configs": endpoint_configs,
            "models": models,
            "notebook_instances": notebook_instances,
            "training_jobs": training_jobs,
        },
        "cloudformation_active_stacks": active_stacks,
        "apigateway_apis": apis,
        "lambda_functions": lambdas,
        "ec2": {
            "active_instances": ec2_instances,
            "active_volumes": ebs_volumes,
        },
        "cloudwatch_log_groups": log_groups,
        "s3": s3_summary,
        "tagged_resources": tagged_resources,
        "is_clean_serving": is_clean_serving,
        "errors": errors,
    }


def _flatten_ce_results(response: dict[str, Any], key_names: tuple[str, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for period in response.get("ResultsByTime", []):
        tp = period.get("TimePeriod", {})
        for group in period.get("Groups", []):
            keys = list(group.get("Keys", []))
            cost = group.get("Metrics", {}).get("UnblendedCost", {})
            row: dict[str, Any] = {
                "start": tp.get("Start"),
                "end": tp.get("End"),
                "amount_usd": round(float(cost.get("Amount", 0.0)), 6),
                "unit": cost.get("Unit", "USD"),
            }
            for idx, kname in enumerate(key_names):
                row[kname] = keys[idx] if idx < len(keys) else ""
            rows.append(row)
    return rows


def query_cost_explorer_e06(
    session: Any,
    *,
    start_date: str,
    end_date: str,
    project_tag: str = "HousePricePrediction",
    owner_tag: str = "24110391",
) -> dict[str, Any]:
    """Truy vấn Cost Explorer (us-east-1) theo Region/Service và theo nhãn Project."""
    fallback_note = (
        "AWS Learner Lab không cấp quyền Cost Explorer; sử dụng đối soát số dư Learner Lab "
        "kết hợp bảng tính mức sử dụng thực tế theo Region và tài nguyên."
    )
    try:
        ce = session.client("ce", region_name="us-east-1")
        time_period = {"Start": start_date, "End": end_date}

        res_region_service = ce.get_cost_and_usage(
            TimePeriod=time_period,
            Granularity="MONTHLY",
            Metrics=["UnblendedCost"],
            GroupBy=[
                {"Type": "DIMENSION", "Key": "REGION"},
                {"Type": "DIMENSION", "Key": "SERVICE"},
            ],
        )
        res_tag_region = ce.get_cost_and_usage(
            TimePeriod=time_period,
            Granularity="MONTHLY",
            Metrics=["UnblendedCost"],
            Filter={
                "Tags": {
                    "Key": "Project",
                    "Values": [project_tag],
                }
            },
            GroupBy=[
                {"Type": "TAG", "Key": "Project"},
                {"Type": "DIMENSION", "Key": "REGION"},
            ],
        )
        return {
            "available": True,
            "time_period": time_period,
            "tag_filter": {"Project": project_tag, "Owner": owner_tag},
            "by_region_and_service": _flatten_ce_results(res_region_service, ("region", "service")),
            "by_project_tag_and_region": _flatten_ce_results(res_tag_region, ("project_tag", "region")),
        }
    except Exception as exc:
        err = _safe_error_record("ce:GetCostAndUsage", exc)
        return {
            "available": False,
            "time_period": {"Start": start_date, "End": end_date},
            "error_code": err["error_code"],
            "error_message": err["error_message"],
            "fallback_note": fallback_note,
        }


def estimate_usage_costs_usd(
    *,
    notebook_hours: float,
    training_billable_seconds: float,
    endpoint_sessions: list[dict[str, Any]],
    s3_total_bytes: int = 0,
    ebs_gb: float = 5.0,
    ebs_days: float = 21.0,
    api_requests: int = 0,
    lambda_requests: int = 0,
    cw_stored_bytes: int = 0,
    lab_balance_start_usd: float = 100.0,
    lab_balance_end_usd: float | None = None,
    pricing: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Ước tính chi phí từng dịch vụ theo đơn giá us-east-1 và đối soát số dư Learner Lab."""
    rates = dict(US_EAST_1_PRICING_USD)
    if pricing:
        rates.update(pricing)

    notebook_cost = notebook_hours * rates["sagemaker_notebook_ml_t3_medium_per_hour"]
    training_hours = training_billable_seconds / 3600.0
    training_cost = training_hours * rates["sagemaker_training_ml_m5_large_per_hour"]

    endpoint_breakdown: list[dict[str, Any]] = []
    endpoint_total_seconds = 0.0
    endpoint_wait_seconds = 0.0
    endpoint_active_seconds = 0.0
    endpoint_total_cost = 0.0
    hosting_rate = rates["sagemaker_hosting_ml_m5_large_per_hour"]

    for sess in endpoint_sessions:
        total_sec = float(sess.get("total_seconds", 0.0))
        if total_sec <= 0.0:
            total_sec = float(sess.get("wait_deploy_seconds", 0.0)) + float(
                sess.get("active_test_seconds", 0.0)
            )
        wait_sec = float(sess.get("wait_deploy_seconds", 0.0))
        active_sec = float(sess.get("active_test_seconds", max(0.0, total_sec - wait_sec)))
        wait_cost = (wait_sec / 3600.0) * hosting_rate
        active_cost = (active_sec / 3600.0) * hosting_rate
        sess_cost = (total_sec / 3600.0) * hosting_rate

        endpoint_total_seconds += total_sec
        endpoint_wait_seconds += wait_sec
        endpoint_active_seconds += active_sec
        endpoint_total_cost += sess_cost

        endpoint_breakdown.append(
            {
                "session": str(sess.get("session", "unnamed")),
                "instance_type": str(sess.get("instance_type", "ml.m5.large")),
                "wait_deploy_seconds": round(wait_sec, 1),
                "active_test_seconds": round(active_sec, 1),
                "total_seconds": round(total_sec, 1),
                "wait_deploy_cost_usd": round(wait_cost, 4),
                "active_test_cost_usd": round(active_cost, 4),
                "total_cost_usd": round(sess_cost, 4),
            }
        )

    s3_gb = s3_total_bytes / (1024 ** 3)
    s3_cost = s3_gb * rates["s3_standard_per_gb_month"]
    ebs_cost = ebs_gb * (ebs_days / 30.0) * rates["ebs_gp2_per_gb_month"]
    apigw_cost = (api_requests / 1_000_000.0) * rates["apigw_http_api_per_million_requests"]
    lambda_cost = (lambda_requests / 1_000_000.0) * rates["lambda_per_million_requests"]
    cw_gb = cw_stored_bytes / (1024 ** 3)
    cw_storage_cost = cw_gb * rates["cw_logs_storage_per_gb_month"]

    estimated_total = (
        notebook_cost
        + training_cost
        + endpoint_total_cost
        + s3_cost
        + ebs_cost
        + apigw_cost
        + lambda_cost
        + cw_storage_cost
    )

    lab_actual_spent_usd: float | None = None
    variance_usd: float | None = None
    if lab_balance_end_usd is not None:
        lab_actual_spent_usd = round(lab_balance_start_usd - lab_balance_end_usd, 2)
        variance_usd = round(lab_actual_spent_usd - estimated_total, 4)

    return {
        "pricing_reference_us_east_1": rates,
        "line_items": {
            "notebook_ml_t3_medium": {
                "hours": round(notebook_hours, 2),
                "estimated_cost_usd": round(notebook_cost, 4),
            },
            "training_ml_m5_large": {
                "billable_seconds": round(training_billable_seconds, 1),
                "billable_hours": round(training_hours, 4),
                "estimated_cost_usd": round(training_cost, 4),
            },
            "hosting_endpoint_ml_m5_large": {
                "wait_deploy_seconds": round(endpoint_wait_seconds, 1),
                "active_test_seconds": round(endpoint_active_seconds, 1),
                "total_seconds": round(endpoint_total_seconds, 1),
                "estimated_cost_usd": round(endpoint_total_cost, 4),
                "sessions": endpoint_breakdown,
            },
            "ebs_notebook_storage": {
                "volume_gb": round(ebs_gb, 2),
                "days": round(ebs_days, 1),
                "estimated_cost_usd": round(ebs_cost, 4),
            },
            "s3_standard_storage": {
                "total_bytes": int(s3_total_bytes),
                "total_gb": round(s3_gb, 6),
                "estimated_cost_usd": round(s3_cost, 4),
            },
            "apigateway_http_api": {
                "requests": int(api_requests),
                "estimated_cost_usd": round(apigw_cost, 4),
            },
            "lambda_requests": {
                "requests": int(lambda_requests),
                "estimated_cost_usd": round(lambda_cost, 4),
            },
            "cloudwatch_logs_storage": {
                "stored_bytes": int(cw_stored_bytes),
                "stored_gb": round(cw_gb, 6),
                "estimated_cost_usd": round(cw_storage_cost, 4),
            },
        },
        "estimated_project_total_usd": round(estimated_total, 4),
        "learner_lab_reconciliation": {
            "balance_start_usd": round(lab_balance_start_usd, 2),
            "balance_end_usd": round(lab_balance_end_usd, 2) if lab_balance_end_usd is not None else None,
            "lab_actual_spent_usd": lab_actual_spent_usd,
            "variance_usd": variance_usd,
        },
    }


def run_full_e06_audit(
    params: dict[str, Any],
    *,
    session: Any = None,
    regions: tuple[str, ...] = ("us-east-1", "us-west-2"),
    start_date: str = "2026-12-09",
    end_date: str | None = None,
    notebook_hours: float = 0.0,
    endpoint_sessions: list[dict[str, Any]] | None = None,
    ebs_days: float = 21.0,
    api_requests: int = 30,
    lambda_requests: int = 30,
    lab_balance_start_usd: float = 100.0,
    lab_balance_end_usd: float | None = None,
) -> dict[str, Any]:
    """Chạy đầy đủ đối soát E06 theo danh sách Region và nhãn tài nguyên."""
    import boto3

    primary_region = str(params["region"])
    project_tag = str(params["tags"]["Project"])
    owner_tag = str(params["tags"]["Owner"])
    bucket_name = str(params["bucket"])

    boto_session = session or boto3.Session(region_name=primary_region)
    sts = boto_session.client("sts", region_name=primary_region)
    account_id = sts.get_caller_identity()["Account"]
    now_utc = datetime.now(timezone.utc)
    resolved_end_date = end_date or now_utc.strftime("%Y-%m-%d")

    region_audits: dict[str, dict[str, Any]] = {}
    for region in regions:
        region_audits[region] = audit_region_resources(
            boto_session,
            region=region,
            project_tag=project_tag,
            owner_tag=owner_tag,
            bucket_name=bucket_name if region == primary_region else None,
        )

    primary_audit = region_audits[primary_region]
    training_jobs = primary_audit["sagemaker"]["training_jobs"]
    discovered_billable = sum(
        float(job["billable_time_seconds"])
        for job in training_jobs
        if job.get("billable_time_seconds") is not None
    )
    training_billable_seconds = (
        discovered_billable if discovered_billable > 0 else float(DEFAULT_TRAINING_BILLABLE_SECONDS)
    )

    s3_total_bytes = int((primary_audit.get("s3") or {}).get("total_bytes", 0))
    cw_stored_bytes = sum(
        int(grp.get("stored_bytes", 0)) for grp in primary_audit.get("cloudwatch_log_groups", [])
    )
    nb_volumes = [
        float(nb["volume_size_gb"])
        for nb in primary_audit["sagemaker"]["notebook_instances"]
        if nb.get("volume_size_gb") is not None
    ]
    ebs_gb = max(nb_volumes) if nb_volumes else 5.0

    default_sessions = endpoint_sessions if endpoint_sessions is not None else [
        {
            "session": "week2_buoi_2.3",
            "instance_type": "ml.m5.large",
            "wait_deploy_seconds": 0.0,
            "active_test_seconds": 396.0,
            "total_seconds": 396.0,
        },
        {
            "session": "week3_buoi_3.3",
            "instance_type": "ml.m5.large",
            "wait_deploy_seconds": 227.5,
            "active_test_seconds": 229.4,
            "total_seconds": 456.9,
        },
    ]

    cost_explorer = query_cost_explorer_e06(
        boto_session,
        start_date=start_date,
        end_date=resolved_end_date,
        project_tag=project_tag,
        owner_tag=owner_tag,
    )
    cost_estimate = estimate_usage_costs_usd(
        notebook_hours=notebook_hours,
        training_billable_seconds=training_billable_seconds,
        endpoint_sessions=default_sessions,
        s3_total_bytes=s3_total_bytes,
        ebs_gb=ebs_gb,
        ebs_days=ebs_days,
        api_requests=api_requests,
        lambda_requests=lambda_requests,
        cw_stored_bytes=cw_stored_bytes,
        lab_balance_start_usd=lab_balance_start_usd,
        lab_balance_end_usd=lab_balance_end_usd,
    )

    cross_regions = [r for r in regions if r != primary_region]
    cross_region_resource_count = sum(
        len(region_audits[r]["sagemaker"]["endpoints"])
        + len(region_audits[r]["sagemaker"]["endpoint_configs"])
        + len(region_audits[r]["sagemaker"]["models"])
        + len(region_audits[r]["sagemaker"]["notebook_instances"])
        + len(region_audits[r]["cloudformation_active_stacks"])
        + len(region_audits[r]["apigateway_apis"])
        + len(region_audits[r]["lambda_functions"])
        + len(region_audits[r]["ec2"]["active_instances"])
        + region_audits[r]["tagged_resources"]["total_count"]
        for r in cross_regions
    )
    notebook_statuses = {
        nb["name"]: nb["status"] for nb in primary_audit["sagemaker"]["notebook_instances"]
    }

    return {
        "evidence_id": "E06",
        "audited_at_utc": now_utc.isoformat(),
        "account_id": account_id,
        "primary_region": primary_region,
        "regions_checked": list(regions),
        "tag_filter": {"Project": project_tag, "Owner": owner_tag},
        "summary": {
            "primary_region": primary_region,
            "cross_regions_checked": cross_regions,
            "primary_region_clean_serving": bool(primary_audit["is_clean_serving"]),
            "cross_region_resource_count": cross_region_resource_count,
            "tagged_resources_count": int(primary_audit["tagged_resources"]["total_count"]),
            "notebook_statuses": notebook_statuses,
        },
        "region_audits": region_audits,
        "cost_explorer": cost_explorer,
        "usage_cost_estimate": cost_estimate,
    }


def main(argv: list[str] | None = None) -> int:
    if str(INFRA_DIR) not in sys.path:
        sys.path.insert(0, str(INFRA_DIR))
    from deploy_service import load_params

    parser = argparse.ArgumentParser(
        description="CLI đối soát chi phí và tài nguyên E06 theo Region và nhãn (Tuần 4)."
    )
    parser.add_argument(
        "--params",
        default=str(DEFAULT_PARAMS_PATH),
        help="Đường dẫn tệp tham số JSON (mặc định: infra/params.week4.json).",
    )
    parser.add_argument(
        "--regions",
        default="us-east-1,us-west-2",
        help="Danh sách Region kiểm kê, phân cách bởi dấu phẩy.",
    )
    parser.add_argument(
        "--start-date",
        default="2026-12-09",
        help="Ngày bắt đầu truy vấn Cost Explorer (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Ngày kết thúc truy vấn Cost Explorer (mặc định: hôm nay UTC).",
    )
    parser.add_argument(
        "--notebook-hours",
        type=float,
        default=0.0,
        help="Tổng số giờ thực chạy notebook ml.t3.medium trong cả đợt.",
    )
    parser.add_argument(
        "--ebs-days",
        type=float,
        default=21.0,
        help="Số ngày lưu trữ EBS gp2 gắn với notebook.",
    )
    parser.add_argument(
        "--lab-balance-start",
        type=float,
        default=100.0,
        help="Số dư AWS Learner Lab đầu kỳ (USD).",
    )
    parser.add_argument(
        "--lab-balance-end",
        type=float,
        default=None,
        help="Số dư AWS Learner Lab cuối kỳ (USD).",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Nếu chỉ định, lưu báo cáo JSON vào đường dẫn này.",
    )

    args = parser.parse_args(argv)
    params = load_params(args.params)
    regions = tuple(r.strip() for r in args.regions.split(",") if r.strip())

    report = run_full_e06_audit(
        params,
        regions=regions,
        start_date=args.start_date,
        end_date=args.end_date,
        notebook_hours=args.notebook_hours,
        ebs_days=args.ebs_days,
        lab_balance_start_usd=args.lab_balance_start,
        lab_balance_end_usd=args.lab_balance_end,
    )
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
