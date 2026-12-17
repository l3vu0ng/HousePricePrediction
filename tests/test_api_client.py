"""Kiểm thử client SigV4, cấu hình API Gateway và notebook Buổi 2.4."""

from __future__ import annotations

import ast
from io import BytesIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import api_client  # noqa: E402


CONFIG_PATH = ROOT / "infra" / "apigw_w2_config.json"
NOTEBOOK_PATH = ROOT / "notebooks" / "05_week2_api_gateway.ipynb"


class TestWeek2ApiGateway(unittest.TestCase):
    def test_url_and_source_arn_builders(self) -> None:
        self.assertEqual(
            api_client.build_predict_url("https://abc123.execute-api.us-east-1.amazonaws.com/", "v1", "/predict"),
            "https://abc123.execute-api.us-east-1.amazonaws.com/v1/predict",
        )
        self.assertEqual(
            api_client.build_predict_url("https://abc123.execute-api.us-east-1.amazonaws.com", "$default", "/predict"),
            "https://abc123.execute-api.us-east-1.amazonaws.com/predict",
        )
        self.assertEqual(
            api_client.build_lambda_invoke_source_arn(
                region="us-east-1",
                account_id="339713166540",
                api_id="abc123",
                stage_name="v1",
            ),
            "arn:aws:execute-api:us-east-1:339713166540:abc123/v1/POST/predict",
        )

    def test_send_http_post_handles_200_and_http_errors(self) -> None:
        fake_ok = MagicMock()
        fake_ok.status = 200
        fake_ok.headers = {"Apigw-Requestid": "req-ok-1"}
        fake_ok.read.return_value = b'{"predicted_price": 124699.75, "currency": "USD"}'
        fake_ok.__enter__.return_value = fake_ok
        fake_ok.__exit__.return_value = None

        with patch("urllib.request.urlopen", return_value=fake_ok):
            res_200 = api_client.send_http_post("https://example.com/v1/predict", b"{}", {"Content-Type": "application/json"})
        self.assertEqual(res_200["status_code"], 200)
        self.assertEqual(res_200["body_json"]["predicted_price"], 124699.75)

        err_403 = urllib.error.HTTPError(
            url="https://example.com/v1/predict",
            code=403,
            msg="Forbidden",
            hdrs={"Apigw-Requestid": "req-403-1"},
            fp=BytesIO(b'{"message":"Forbidden"}'),
        )
        with patch("urllib.request.urlopen", side_effect=err_403):
            res_403 = api_client.send_http_post("https://example.com/v1/predict", b"{}", {"Content-Type": "application/json"})
        self.assertEqual(res_403["status_code"], 403)
        self.assertEqual(res_403["body_json"]["message"], "Forbidden")

    def test_apigw_config_contract(self) -> None:
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(cfg["protocol_type"], "HTTP")
        self.assertEqual(cfg["route"]["route_key"], "POST /predict")
        self.assertEqual(cfg["route"]["authorization_type"], "AWS_IAM")
        self.assertEqual(cfg["integration"]["payload_format_version"], "2.0")
        self.assertEqual(cfg["tags"]["Project"], "HousePricePrediction")
        self.assertEqual(cfg["tags"]["Owner"], "24110391")

    def test_session24_notebook_syntax_and_contracts(self) -> None:
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).strip()]
        self.assertEqual(len(code_cells), 5)

        full_code = ""
        for idx, cell in enumerate(code_cells, start=1):
            source = "".join(cell["source"])
            ast.parse(source, filename=f"{NOTEBOOK_PATH.name}#cell{idx}")
            full_code += "\n" + source

        for token in ("AWS_IAM", "SigV4Auth", "execute-api", "POST /predict", "delete_api", "apigw_test_report.json"):
            self.assertIn(token, full_code)


if __name__ == "__main__":
    unittest.main(verbosity=2)
