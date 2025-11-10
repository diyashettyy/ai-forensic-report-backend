from backend.api import parse_transcript_entries
from fastapi.testclient import TestClient


def test_upload_reject_invalid_mime(client: TestClient):
    # text/plain should be rejected by server-side validation
    files = {"file": ("notes.txt", b"hello", "text/plain")}
    res = client.post("/upload", files=files)
    assert res.status_code == 400
    body = res.json()
    assert "Invalid file type" in body.get("detail", "")


def test_parse_transcript_entries_unit():
    sample = (
        "SPEAKER 1 0:00:15 This is a test transcript for the forensic interview.\n"
        "SPEAKER 1 0:00:45 The suspect was reportedly seen at 2:30 PM entering the building.\n"
        "SPEAKER 1 0:01:10 A witness described a dark jacket and a distinctive tattoo on the right hand.\n"
    )
    entries = parse_transcript_entries(sample)
    assert isinstance(entries, list)
    assert len(entries) == 3

    # Check structure of first entry
    e1 = entries[0]
    assert e1.id == "1"
    assert e1.speaker == "SPEAKER 1"
    assert e1.timestamp == "0:00:15"
    assert "forensic interview" in e1.text

    # Check another entry
    e2 = entries[1]
    assert e2.id == "2"
    assert e2.timestamp == "0:00:45"
    assert "2:30 PM" in e2.text
