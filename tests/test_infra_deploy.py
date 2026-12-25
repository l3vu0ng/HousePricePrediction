"""Kiểm thử đơn vị cho template CloudFormation, CLI triển khai từ Git và notebook E2E Tuần 3."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import sys
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "infra"))

import deploy_service  # noqa: E402


CFN_PATH = ROOT / "infra" / "serving_api_cfn.yaml"
PARAMS_W3_PATH = ROOT / "infra" / "params.week3.json"
PARAMS_EX_PATH = ROOT / "infra" / "params.example.json"
NB07_PATH = ROOT / "notebooks" / "07_week3_e2e_integration_cloudwatch.ipynb"


class TestWeek3InfraDeploy(unittest.TestCase):
    def test_params_files_and_role_resolution(self) -> None:
        w3 = deploy_service.load_params(PARAMS_W3_PATH)
        ex = deploy_service.load_params(PARAMS_EX_PATH)

        self.assertEqual(w3["region"], "us-east-1")
        self.assertEqual(w3["instance_type"], "ml.m5.large")
        self.assertEqual(w3["instance_count"], 1)
        self.assertEqual(w3["tags"]["Project"], "HousePricePrediction")
        self.assertEqual(w3["tags"]["Owner"], "24110391")
        self.assertTrue(w3["model_artifact_uri"].endswith("model.tar.gz"))

        resolved = deploy_service.resolve_role_arn(ex, "339713166540")
        self.assertEqual(resolved, "arn:aws:iam::339713166540:role/LabRole")

    def test_lambda_zip_packaging_from_git_sources(self) -> None:
        zip_bytes, sha256 = deploy_service.build_lambda_zip_bytes()
        self.assertEqual(len(sha256), 64)
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = set(zf.namelist())
            self.assertEqual(names, {"handler.py", "feature_schema.json"})
            schema = json.loads(zf.read("feature_schema.json").decode("utf-8"))
            self.assertEqual(len(schema["features"]), 6)

    def test_cfn_template_uses_labrole_and_access_logs(self) -> None:
        text = CFN_PATH.read_text(encoding="utf-8")
        # Không được tạo IAM Role mới trong AWS Learner Lab
        self.assertNotIn("AWS::IAM::Role", text)
        self.assertNotIn("AWS::IAM::User", text)

        for required_token in (
            "LabRoleArn",
            "AWS::Logs::LogGroup",
            "AWS::Lambda::Function",
            "AWS::ApiGatewayV2::Api",
            "AWS::ApiGatewayV2::Integration",
            "AWS::ApiGatewayV2::Route",
            "AWS::ApiGatewayV2::Stage",
            "AWS::Lambda::Permission",
            "AuthorizationType: AWS_IAM",
            "AccessLogSettings:",
            "$context.requestId",
            "PayloadFormatVersion: \"2.0\"",
            "POST /predict",
        ):
            self.assertIn(required_token, text)

        params = deploy_service.load_params(PARAMS_W3_PATH)
        cfn_params = deploy_service.build_cfn_parameters(
            params,
            role_arn=params["role_arn"],
            lambda_code_bucket=params["bucket"],
            lambda_code_key="infra/lambda/test.zip",
        )
        keys = {p["ParameterKey"] for p in cfn_params}
        self.assertIn("LabRoleArn", keys)
        self.assertIn("AccessLogGroupName", keys)
        self.assertIn("EndpointName", keys)
        self.assertIn("ModelVersion", keys)

    def test_access_log_format_contains_request_id_json(self) -> None:
        parsed = json.loads(deploy_service.ACCESS_LOG_FORMAT)
        self.assertEqual(parsed["request_id"], "$context.requestId")
        self.assertEqual(parsed["status"], "$context.status")
        self.assertEqual(parsed["route_key"], "$context.routeKey")

    def test_notebook07_syntax_and_contracts(self) -> None:
        nb = json.loads(NB07_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 6)

        full_code = ""
        for idx, cell in enumerate(code_cells, start=1):
            src = "".join(cell["source"])
            ast.parse(src, filename=f"{NB07_PATH.name}#cell{idx}")
            full_code += "\n" + src

        for token in (
            "deploy_api_stack",
            "deploy_endpoint",
            "teardown_endpoint",
            "teardown_api_stack",
            "invoke_predict_api",
            "ModelLatency",
            "Invocations",
            "filter_log_events",
        ):
            self.assertIn(token, full_code)


if __name__ == "__main__":
    unittest.main(verbosity=2)
