import os
import sys
import json
import shutil

# Ensure project root on sys.path
ROOT = r"s:\college\diya-mjorproj"
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.api import process_job, _get_job  # type: ignore

def main():
    # Force fast deterministic path that avoids heavy ML
    os.environ["BACKEND_TEST_MODE"] = "1"

    job_id = "job_sections_test"
    job_dir = os.path.join("uploads", job_id)
    os.makedirs(job_dir, exist_ok=True)

    # Provide a file path even in test mode (it won't be used for transcription)
    src = os.path.join("backend", "dataset", "interrogation.mp3")
    dest = os.path.join(job_dir, "interrogation.mp3")
    try:
        shutil.copyfile(src, dest)
    except Exception:
        # If copy fails, still proceed (TEST_MODE uses stub transcript)
        dest = src

    # Run pipeline
    process_job(job_id, dest, "interrogation.mp3")

    job = _get_job(job_id) or {}
    report = job.get("report", {})
    out = {
        "id": job_id,
        "status": job.get("status"),
        "execLen": len(report.get("executiveSummary", "")),
        "keyFindings": report.get("keyFindings", []),
        "recommendations": report.get("recommendations", []),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
