"""Kiểm thử AWS Lambda handler và notebook Buổi 2.3 (Endpoint & Lambda)."""

from __future__ import annotations

import ast
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "lambda_predict"))

import handler as lambda_mod  # noqa: E402


HANDLER_PATH = ROOT / "src" / "lambda_predict" / "handler.py"
VALID_EVENT_PATH = ROOT / "tests" / "events" / "sample_valid_event.json"
INVALID_EVENT_PATH = ROOT / "tests" / "events" / "sample_invalid_event.json"
NOTEBOOK_PATH = ROOT / "notebooks" / "04_week2_endpoint_lambda.ipynb"


class _FakeSageMakerError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.response = {"Error": {"Code": code, "Message": message}}


class TestLambdaPredictHandler(unittest.TestCase):
    def _mock_runtime(self, response_text: str = "124699.75\n") -> MagicMock:
        client = MagicMock()
        client.invoke_endpoint.return_value = {"Body": BytesIO(response_text.encode("utf-8"))}
        return client

    def test_valid_reversed_key_event_returns_200_and_exact_csv(self) -> None:
        event = json.loads(VALID_EVENT_PATH.read_text(encoding="utf-8"))
        mock_client = self._mock_runtime("124699.75123\n")

        with patch.dict(
            os.environ,
            {"ENDPOINT_NAME": "hpp-24110391-endpoint-w2", "MODEL_VERSION": "hpp-xgb-run-20261217-114009-d4"},
        ):
            resp = lambda_mod.lambda_handler(event, runtime_client=mock_client)

        self.assertEqual(resp["statusCode"], 200)
        body = json.loads(resp["body"])
        self.assertEqual(body["predicted_price"], 124699.75)
        self.assertEqual(body["currency"], "USD")
        self.assertEqual(body["request_id"], "w2-test-valid-001")

        mock_client.invoke_endpoint.assert_called_once_with(
            EndpointName="hpp-24110391-endpoint-w2",
            ContentType="text/csv",
            Accept="text/csv",
            Body=b"896,11622,5,1961,1,1",
        )

    def test_base64_encoded_body_supported(self) -> None:
        raw_json = json.dumps(
            {
                "living_area_sqft": 1650,
                "lot_area_sqft": 9000,
                "overall_quality": 7,
                "year_built": 2003,
                "full_bath": 2,
                "garage_cars": 2,
            }
        )
        event = {
            "version": "2.0",
            "requestContext": {"requestId": "req-b64"},
            "body": base64.b64encode(raw_json.encode("utf-8")).decode("ascii"),
            "isBase64Encoded": True,
        }
        mock_client = self._mock_runtime("215000.4")

        with patch.dict(os.environ, {"ENDPOINT_NAME": "ep-test"}):
            resp = lambda_mod.lambda_handler(event, runtime_client=mock_client)

        self.assertEqual(resp["statusCode"], 200)
        mock_client.invoke_endpoint.assert_called_once()
        self.assertEqual(mock_client.invoke_endpoint.call_args.kwargs["Body"], b"1650,9000,7,2003,2,2")

    def test_invalid_payloads_return_400_without_calling_endpoint(self) -> None:
        invalid_event = json.loads(INVALID_EVENT_PATH.read_text(encoding="utf-8"))
        bad_cases = [
            invalid_event,
            {"body": "{bad json", "requestContext": {"requestId": "r1"}},
            {"body": "", "requestContext": {"requestId": "r2"}},
            {"body": "[1,2,3]", "requestContext": {"requestId": "r3"}},
            {
                "body": json.dumps(
                    {
                        "living_area_sqft": 1650,
                        "lot_area_sqft": 9000,
                        "overall_quality": 7,
                        "year_built": 2003,
                        "full_bath": True,  # bool không được coi là int
                        "garage_cars": 2,
                    }
                ),
                "requestContext": {"requestId": "r4"},
            },
            {
                "body": json.dumps(
                    {
                        "living_area_sqft": 0,
                        "lot_area_sqft": 9000,
                        "overall_quality": 7,
                        "year_built": 2003,
                        "full_bath": 2,
                        "garage_cars": 2,
                        "extra_field": 1,
                    }
                ),
                "requestContext": {"requestId": "r5"},
            },
            {
                "body": json.dumps(
                    {
                        "living_area_sqft": 1650,
                        "lot_area_sqft": 9000,
                        "overall_quality": 7,
                        "year_built": 2003,
                        "full_bath": 1.5,
                        "garage_cars": -1,
                    }
                ),
                "requestContext": {"requestId": "r6"},
            },
        ]

        with patch.dict(os.environ, {"ENDPOINT_NAME": "ep-test"}):
            for case in bad_cases:
                mock_client = self._mock_runtime()
                resp = lambda_mod.lambda_handler(case, runtime_client=mock_client)
                self.assertEqual(resp["statusCode"], 400, f"Case failed: {case}")
                body = json.loads(resp["body"])
                self.assertIn("details", body)
                self.assertTrue(len(body["details"]) >= 1)
                mock_client.invoke_endpoint.assert_not_called()

    def test_unavailable_endpoint_returns_clean_503_without_internal_leaks(self) -> None:
        event = json.loads(VALID_EVENT_PATH.read_text(encoding="utf-8"))
        mock_client = MagicMock()
        mock_client.invoke_endpoint.side_effect = _FakeSageMakerError(
            "ValidationError",
            "Endpoint arn:aws:sagemaker:us-east-1:339713166540:endpoint/hpp-24110391-endpoint-w2 not found",
        )

        with patch.dict(os.environ, {"ENDPOINT_NAME": "hpp-24110391-endpoint-w2"}):
            resp = lambda_mod.lambda_handler(event, runtime_client=mock_client)

        self.assertEqual(resp["statusCode"], 503)
        self.assertNotIn("Traceback", resp["body"])
        self.assertNotIn("arn:aws", resp["body"])
        body = json.loads(resp["body"])
        self.assertEqual(body["request_id"], "w2-test-valid-001")

        # Kiểm tra thêm khi thiếu biến môi trường ENDPOINT_NAME
        with patch.dict(os.environ, {"ENDPOINT_NAME": ""}):
            resp_no_env = lambda_mod.lambda_handler(event, runtime_client=mock_client)
        self.assertEqual(resp_no_env["statusCode"], 503)

    def test_session23_notebook_syntax_and_handler_sync(self) -> None:
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 6)

        full_code = ""
        embedded_handler = None
        for idx, cell in enumerate(code_cells, start=1):
            source = "".join(cell["source"])
            tree = ast.parse(source, filename=f"{NOTEBOOK_PATH.name}#cell{idx}")
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id == "LAMBDA_HANDLER_CODE":
                            embedded_handler = ast.literal_eval(node.value)
            full_code += "\n" + source

        self.assertEqual(embedded_handler, HANDLER_PATH.read_text(encoding="utf-8"))
        for expected_token in ("ml.m5.large", "delete_endpoint", "delete_endpoint_config", "delete_model", "list_endpoints"):
            self.assertIn(expected_token, full_code)


if __name__ == "__main__":
    unittest.main(verbosity=2)
