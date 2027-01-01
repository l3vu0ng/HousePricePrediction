"""Kiểm thử đơn vị cho cấu hình, mô-đun đối soát chi phí E06 và notebooks Tuần 4."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "infra"))
sys.path.insert(0, str(ROOT / "src"))

import cost_audit  # noqa: E402
import deploy_service  # noqa: E402


PARAMS_W3_PATH = ROOT / "infra" / "params.week3.json"
PARAMS_W4_PATH = ROOT / "infra" / "params.week4.json"
NB08_PATH = ROOT / "notebooks" / "08_week4_acceptance_and_demo.ipynb"
NB09_PATH = ROOT / "notebooks" / "09_week4_cost_audit_e06.ipynb"


class _FakeClientError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.response = {"Error": {"Code": code, "Message": message}}


class _FakePaginator:
    def __init__(self, pages: list[dict]) -> None:
        self._pages = pages

    def paginate(self, **kwargs):
        yield from self._pages


class _FakeS3Client:
    def get_paginator(self, op_name: str):
        assert op_name == "list_objects_v2"
        return _FakePaginator(
            [
                {
                    "Contents": [
                        {"Key": "raw/AmesHousing.csv", "Size": 1000},
                        {"Key": "models/run-1/model.tar.gz", "Size": 54180},
                        {"Key": "reports/week3/predictions_test.csv", "Size": 39254},
                        {"Key": "misc_file.txt", "Size": 100},
                    ]
                }
            ]
        )


class _FakeSageMakerClient:
    def list_endpoints(self, **kwargs):
        return {"Endpoints": []}

    def list_endpoint_configs(self, **kwargs):
        return {"EndpointConfigs": []}

    def list_models(self, **kwargs):
        return {"Models": []}

    def list_notebook_instances(self, **kwargs):
        return {
            "NotebookInstances": [
                {
                    "NotebookInstanceName": "hpp-24110391-nb",
                    "NotebookInstanceStatus": "Stopped",
                    "InstanceType": "ml.t3.medium",
                }
            ]
        }

    def describe_notebook_instance(self, **kwargs):
        return {"VolumeSizeInGB": 5}

    def list_training_jobs(self, **kwargs):
        return {
            "TrainingJobSummaries": [
                {
                    "TrainingJobName": "hpp-xgb-run-20261217-114009-d4",
                    "TrainingJobStatus": "Completed",
                }
            ]
        }

    def describe_training_job(self, **kwargs):
        return {
            "TrainingJobStatus": "Completed",
            "ResourceConfig": {"InstanceType": "ml.m5.large"},
            "TrainingTimeInSeconds": 134,
            "BillableTimeInSeconds": 134,
        }


class _FakeCloudFormationClient:
    def list_stacks(self, **kwargs):
        return {
            "StackSummaries": [
                {"StackName": "hpp-24110391-serving-w3", "StackStatus": "DELETE_COMPLETE"}
            ]
        }


class _FakeApiGatewayClient:
    def get_apis(self, **kwargs):
        return {"Items": []}


class _FakeLambdaClient:
    def list_functions(self, **kwargs):
        return {"Functions": []}


class _FakeEC2Client:
    def describe_instances(self, **kwargs):
        return {"Reservations": []}

    def describe_volumes(self, **kwargs):
        return {"Volumes": []}


class _FakeLogsClient:
    def describe_log_groups(self, **kwargs):
        prefix = kwargs.get("logGroupNamePrefix", "")
        if prefix == "/aws/apigateway/hpp-":
            return {
                "logGroups": [
                    {
                        "logGroupName": "/aws/apigateway/hpp-24110391-http-api-w3",
                        "storedBytes": 2048,
                        "retentionInDays": 14,
                    }
                ]
            }
        return {"logGroups": []}


class _FakeTaggingClient:
    def get_resources(self, **kwargs):
        for tf in kwargs.get("TagFilters", []):
            assert set(tf.keys()) == {"Key", "Values"}, f"TagFilter sai schema boto3: {tf}"
            assert isinstance(tf["Values"], list) and len(tf["Values"]) >= 1
        return {
            "ResourceTagMappingList": [
                {
                    "ResourceARN": "arn:aws:s3:::hpp-24110391-use1-280606",
                    "Tags": [
                        {"Key": "Project", "Value": "HousePricePrediction"},
                        {"Key": "Owner", "Value": "24110391"},
                    ],
                },
                {
                    "ResourceARN": "arn:aws:sagemaker:us-east-1:339713166540:notebook-instance/hpp-24110391-nb",
                    "Tags": [
                        {"Key": "Project", "Value": "HousePricePrediction"},
                        {"Key": "Owner", "Value": "24110391"},
                    ],
                },
            ],
            "PaginationToken": "",
        }


class _FakeCEClient:
    def __init__(self, deny: bool = False) -> None:
        self._deny = deny

    def get_cost_and_usage(self, **kwargs):
        if self._deny:
            raise _FakeClientError("AccessDeniedException", "User is not authorized to perform ce:GetCostAndUsage")
        group_by = kwargs.get("GroupBy", [])
        if group_by and group_by[0].get("Type") == "TAG":
            return {
                "ResultsByTime": [
                    {
                        "TimePeriod": {"Start": "2026-12-01", "End": "2026-12-30"},
                        "Groups": [
                            {
                                "Keys": ["Project$HousePricePrediction", "us-east-1"],
                                "Metrics": {"UnblendedCost": {"Amount": "1.12", "Unit": "USD"}},
                            }
                        ],
                    }
                ]
            }
        return {
            "ResultsByTime": [
                {
                    "TimePeriod": {"Start": "2026-12-01", "End": "2026-12-30"},
                    "Groups": [
                        {
                            "Keys": ["us-east-1", "Amazon SageMaker"],
                            "Metrics": {"UnblendedCost": {"Amount": "1.05", "Unit": "USD"}},
                        }
                    ],
                }
            ]
        }


class _FakeSession:
    def __init__(self, deny_ce: bool = False) -> None:
        self._deny_ce = deny_ce

    def client(self, service_name: str, region_name: str = "us-east-1"):
        mapping = {
            "s3": _FakeS3Client(),
            "sagemaker": _FakeSageMakerClient(),
            "cloudformation": _FakeCloudFormationClient(),
            "apigatewayv2": _FakeApiGatewayClient(),
            "lambda": _FakeLambdaClient(),
            "ec2": _FakeEC2Client(),
            "logs": _FakeLogsClient(),
            "resourcegroupstaggingapi": _FakeTaggingClient(),
            "ce": _FakeCEClient(deny=self._deny_ce),
        }
        return mapping[service_name]


class TestWeek4Readiness(unittest.TestCase):
    def test_params_week4_contract_matches_week3_model(self) -> None:
        w3 = deploy_service.load_params(PARAMS_W3_PATH)
        w4 = deploy_service.load_params(PARAMS_W4_PATH)

        self.assertEqual(w4["region"], "us-east-1")
        self.assertEqual(w4["instance_type"], "ml.m5.large")
        self.assertEqual(w4["instance_count"], 1)
        self.assertEqual(w4["tags"], {"Project": "HousePricePrediction", "Owner": "24110391"})
        self.assertEqual(w4["model_artifact_uri"], w3["model_artifact_uri"])
        self.assertEqual(w4["model_version"], w3["model_version"])
        self.assertEqual(w4["container_image_uri"], w3["container_image_uri"])

        for key in (
            "endpoint_name",
            "lambda_function_name",
            "api_name",
            "access_log_group_name",
            "stack_name",
        ):
            self.assertTrue(w4[key].endswith("-w4"), f"{key} phải kết thúc bằng -w4: {w4[key]}")

    def test_build_hosting_resource_names_dynamic_and_sagemaker_valid(self) -> None:
        model_name, config_name = deploy_service.build_hosting_resource_names(
            "hpp-24110391-endpoint-w4", "20261230-120000"
        )
        self.assertIn("w4", model_name)
        self.assertIn("w4", config_name)
        self.assertNotIn("w3", model_name)
        self.assertNotIn("w3", config_name)
        self.assertLessEqual(len(model_name), 63)
        self.assertLessEqual(len(config_name), 63)

        long_model, long_cfg = deploy_service.build_hosting_resource_names(
            "a" * 80 + "-endpoint", "20261230-120000"
        )
        self.assertLessEqual(len(long_model), 63)
        self.assertLessEqual(len(long_cfg), 63)

    def test_cost_audit_usage_estimation_and_lab_balance_variance(self) -> None:
        est = cost_audit.estimate_usage_costs_usd(
            notebook_hours=10.0,
            training_billable_seconds=278.0,
            endpoint_sessions=[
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
            ],
            s3_total_bytes=10 * 1024 ** 2,
            ebs_gb=5.0,
            ebs_days=21.0,
            api_requests=30,
            lambda_requests=30,
            cw_stored_bytes=1024 ** 2,
            lab_balance_start_usd=100.0,
            lab_balance_end_usd=98.50,
        )
        li = est["line_items"]
        self.assertAlmostEqual(li["notebook_ml_t3_medium"]["estimated_cost_usd"], 0.5, places=4)
        self.assertAlmostEqual(
            li["training_ml_m5_large"]["estimated_cost_usd"],
            round((278.0 / 3600.0) * 0.115, 4),
            places=4,
        )
        self.assertAlmostEqual(
            li["hosting_endpoint_ml_m5_large"]["wait_deploy_seconds"], 227.5, places=1
        )
        self.assertAlmostEqual(
            li["hosting_endpoint_ml_m5_large"]["active_test_seconds"], 625.4, places=1
        )
        self.assertAlmostEqual(
            li["hosting_endpoint_ml_m5_large"]["total_seconds"], 852.9, places=1
        )
        self.assertEqual(est["learner_lab_reconciliation"]["lab_actual_spent_usd"], 1.5)
        self.assertAlmostEqual(
            est["learner_lab_reconciliation"]["variance_usd"],
            round(1.5 - est["estimated_project_total_usd"], 4),
            places=4,
        )

    def test_cost_audit_region_and_cost_explorer_fallback(self) -> None:
        session_ok = _FakeSession(deny_ce=False)
        audit = cost_audit.audit_region_resources(
            session_ok,
            region="us-east-1",
            bucket_name="hpp-24110391-use1-280606",
        )
        self.assertTrue(audit["is_clean_serving"])
        self.assertEqual(audit["tagged_resources"]["total_count"], 2)
        self.assertIn("s3", audit["tagged_resources"]["by_service"])
        self.assertIn("sagemaker", audit["tagged_resources"]["by_service"])
        self.assertEqual(audit["s3"]["by_prefix"]["raw/"]["object_count"], 1)
        self.assertEqual(audit["s3"]["by_prefix"]["models/"]["object_count"], 1)
        self.assertEqual(audit["s3"]["by_prefix"]["reports/"]["object_count"], 1)
        self.assertEqual(audit["s3"]["by_prefix"]["other/"]["object_count"], 1)

        ce_ok = cost_audit.query_cost_explorer_e06(
            session_ok, start_date="2026-12-09", end_date="2026-12-30"
        )
        self.assertTrue(ce_ok["available"])
        self.assertEqual(ce_ok["by_region_and_service"][0]["region"], "us-east-1")
        self.assertEqual(ce_ok["by_project_tag_and_region"][0]["amount_usd"], 1.12)

        session_denied = _FakeSession(deny_ce=True)
        ce_denied = cost_audit.query_cost_explorer_e06(
            session_denied, start_date="2026-12-09", end_date="2026-12-30"
        )
        self.assertFalse(ce_denied["available"])
        self.assertEqual(ce_denied["error_code"], "AccessDeniedException")
        self.assertIn("Learner Lab", ce_denied["fallback_note"])

    def test_notebook08_and_09_syntax_and_contracts(self) -> None:
        nb_contracts = {
            NB08_PATH: (
                "deploy_api_stack",
                "deploy_endpoint",
                "invoke_predict_api",
                "teardown_endpoint",
                "teardown_api_stack",
                "reports/week4",
                "week4_acceptance_report.json",
                "week4_demo_run_log.json",
            ),
            NB09_PATH: (
                "cost_audit",
                "run_full_e06_audit",
                "reports/week4",
                "e06_cost_resource_audit.json",
                "primary_region_clean_serving",
            ),
        }
        for nb_path, required_tokens in nb_contracts.items():
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
            self.assertGreaterEqual(len(code_cells), 5)

            full_code = ""
            for idx, cell in enumerate(code_cells, start=1):
                src = "".join(cell["source"])
                ast.parse(src, filename=f"{nb_path.name}#cell{idx}")
                full_code += "\n" + src

            for token in required_tokens:
                self.assertIn(token, full_code, f"Thiếu token '{token}' trong {nb_path.name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
