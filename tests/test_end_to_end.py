import time
from typing import Dict, Any

from fastapi.testclient import TestClient


def _upload_test_audio(client: TestClient) -> Dict[str, Any]:
    # Minimal WAV header bytes (not a valid audio, but server is in TEST_MODE and won't read it)
    fake_audio = b"RIFF$\x00\x00\x00WAVEfmt " + b"\x00" * 32
    files = {"file": ("test.wav", fake_audio, "audio/wav")}
    res = client.post("/upload", files=files)
    assert res.status_code == 200, res.text
    return res.json()


def _poll_until_done(client: TestClient, job_id: str, timeout_s: int = 10) -> Dict[str, Any]:
    start = time.time()
    while time.time() - start < timeout_s:
        status_res = client.get(f"/status/{job_id}")
        assert status_res.status_code == 200, status_res.text
        status_body = status_res.json()
        if status_body.get("status") == "completed":
            return status_body
        if status_body.get("status") == "failed":
            raise AssertionError(f"Job failed with error: {status_body.get('error')}")
        time.sleep(0.2)
    raise AssertionError("Timed out waiting for job completion")


def test_upload_status_report_flow(client: TestClient):
    upload_body = _upload_test_audio(client)
    job_id = upload_body["id"]
    assert job_id and job_id.startswith("job_")

    # Poll status until completed
    status_body = _poll_until_done(client, job_id)
    assert status_body["status"] == "completed"
    assert status_body["progress"] == 100

    # Fetch report (may still be 202 for a brief moment if BG task not finished)
    # Poll report for a short time until available
    start = time.time()
    report_body = None
    while time.time() - start < 5:
        rep_res = client.get(f"/reports/{job_id}")
        if rep_res.status_code == 200:
            report_body = rep_res.json()
            break
        assert rep_res.status_code in (200, 202), rep_res.text
        time.sleep(0.2)

    assert report_body is not None, "Report not ready in time"
    assert report_body["id"] == job_id
    assert report_body["status"] == "completed"
    assert isinstance(report_body["transcript"], list) and len(report_body["transcript"]) > 0
    assert isinstance(report_body["executiveSummary"], str)


def test_chat_answer(client: TestClient):
    upload_body = _upload_test_audio(client)
    job_id = upload_body["id"]
    _poll_until_done(client, job_id)

    chat_res = client.post("/chat", json={"job_id": job_id, "question": "When was the suspect seen?"})
    assert chat_res.status_code == 200, chat_res.text
    chat_body = chat_res.json()
    assert chat_body["job_id"] == job_id
    assert isinstance(chat_body["answer"], str) and len(chat_body["answer"]) > 0
