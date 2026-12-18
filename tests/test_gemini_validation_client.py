import io
import json
import socket
import tempfile
import unittest
import urllib.error
from pathlib import Path

from evaluation.gemini_validation_client import BudgetExceeded, ValidationClient, sanitize


KEY = "AIza" + "x" * 30


def body(text="ok"):
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 1, "totalTokenCount": 3},
        "modelVersion": "gemini-3.6-flash",
    }


class FakeResponse:
    def __init__(self, payload=b"", status=200, headers=None, lines=None):
        self.payload = payload
        self.status = status
        self.headers = headers or {}
        self.lines = lines

    def read(self):
        return self.payload

    def __iter__(self):
        return iter(self.lines or [])


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def client(self, transport, maximum=6):
        return ValidationClient(self.root, "gemini-3.6-flash", KEY, maximum, transport)

    def run_client(self, transport, stream=False):
        return self.client(transport).execute("test", {"contents": []}, {"maxOutputTokens": 8}, stream=stream)

    def test_200_valid_generation(self):
        result = self.run_client(lambda *_args, **_kwargs: FakeResponse(json.dumps(body()).encode()))
        self.assertEqual(result["classification"], "success")
        self.assertEqual(result["answer_text"], "ok")

    def test_503_structured_error(self):
        error = {"error": {"code": 503, "status": "UNAVAILABLE", "message": "busy"}}
        def transport(request, timeout):
            raise urllib.error.HTTPError(request.full_url, 503, "busy", {"Retry-After": "2"}, io.BytesIO(json.dumps(error).encode()))
        result = self.run_client(transport)
        self.assertEqual(result["http_status"], 503)
        self.assertEqual(result["provider_error"]["status"], "UNAVAILABLE")

    def test_429_retry_after(self):
        def transport(request, timeout):
            error = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota"}}
            raise urllib.error.HTTPError(request.full_url, 429, "quota", {"Retry-After": "7"}, io.BytesIO(json.dumps(error).encode()))
        result = self.run_client(transport)
        self.assertEqual(result["response_headers"]["retry-after"], "7")

    def test_401(self):
        def transport(request, timeout):
            raise urllib.error.HTTPError(request.full_url, 401, "bad", {}, io.BytesIO(b'{"error":{"status":"UNAUTHENTICATED"}}'))
        self.assertEqual(self.run_client(transport)["http_status"], 401)

    def test_connection_failure(self):
        result = self.run_client(lambda *_a, **_k: (_ for _ in ()).throw(urllib.error.URLError("offline")))
        self.assertEqual(result["classification"], "connection_failure")

    def test_timeout(self):
        result = self.run_client(lambda *_a, **_k: (_ for _ in ()).throw(socket.timeout("late")))
        self.assertEqual(result["classification"], "timeout")

    def test_malformed_json(self):
        result = self.run_client(lambda *_a, **_k: FakeResponse(b"not json"))
        self.assertEqual(result["classification"], "malformed_json")

    def test_empty_response(self):
        result = self.run_client(lambda *_a, **_k: FakeResponse(b""))
        self.assertEqual(result["classification"], "empty_response")

    def test_interrupted_record_reconciliation(self):
        client = self.client(lambda *_a, **_k: None)
        request_id, path = client.reserve("interrupted", {}, False, 10)
        client._update(path, dispatched_at="now", classification="dispatched_outcome_pending")
        self.assertIn(request_id, client.reconcile_incomplete_records())
        self.assertEqual(json.loads(path.read_text())["classification"], "unknown_interrupted_process")

    def test_credential_redaction(self):
        value = sanitize({"x-goog-api-key": KEY, "message": f"leak {KEY}"}, (KEY,))
        self.assertNotIn(KEY, json.dumps(value))

    def test_budget_enforcement(self):
        client = self.client(lambda *_a, **_k: FakeResponse(json.dumps(body()).encode()), maximum=1)
        client.execute("one", {}, {})
        with self.assertRaises(BudgetExceeded):
            client.execute("two", {}, {})

    def test_streaming_parsing(self):
        first = json.dumps(body("hel")); second = json.dumps(body("lo"))
        lines = [f"data: {first}\n".encode(), f"data: {second}\n".encode(), b"data: [DONE]\n"]
        result = self.run_client(lambda *_a, **_k: FakeResponse(lines=lines), stream=True)
        self.assertEqual(result["answer_text"], "hello")
        self.assertTrue(result["stream_complete"])

    def test_streaming_interruption(self):
        partial = {"candidates": [{"content": {"parts": [{"text": "partial"}]}}]}
        lines = [f"data: {json.dumps(partial)}\n".encode()]
        result = self.run_client(lambda *_a, **_k: FakeResponse(lines=lines), stream=True)
        self.assertEqual(result["classification"], "unexpected_response_structure")

    def test_streaming_eof_with_finish_reason(self):
        lines = [f"data: {json.dumps(body('complete'))}\n".encode()]
        result = self.run_client(lambda *_a, **_k: FakeResponse(lines=lines), stream=True)
        self.assertEqual(result["classification"], "success")
        self.assertEqual(result["completion_marker"], "finish_reason_at_eof")

    def test_persistent_final_record(self):
        result = self.run_client(lambda *_a, **_k: FakeResponse(json.dumps(body()).encode()))
        saved = json.loads((self.root / "request_records" / f"{result['request_id']}.json").read_text())
        self.assertTrue(saved["final"])
        self.assertEqual(saved["classification"], "success")


if __name__ == "__main__":
    unittest.main()
