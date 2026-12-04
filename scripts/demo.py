"""Submit the synthetic fixture, review its evidence and read back the decision."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from app.main import create_app


def main():
    os.environ["EVAL_MODE"] = "mock"
    fixture = Path(__file__).resolve().parents[1] / "examples" / "sample_behavior.json"
    with TemporaryDirectory() as directory, TestClient(create_app(Path(directory) / "demo.db")) as api:
        response = api.post("/api/v1/evaluate", json=json.loads(fixture.read_text()))
        response.raise_for_status()
        record = response.json()
        print(f"Mock proposal: {record['total_score']}/100 ({record['status']})")
        for item in record["assessment"]["dimensions"]:
            anchor = item["anchors"][0]
            print(f"  {item['dimension_id']}: level {item['level']}, {anchor['event_id']} → {anchor['quote']}")
        url = response.headers["location"]
        review = api.post(f"{url}/review", json={
            "action": "approve", "reviewer": "demo-reviewer",
            "reason": "Synthetic review decision for the offline walkthrough.",
        })
        review.raise_for_status()
        saved = api.get(url)
        saved.raise_for_status()
        print(f"Stored review: {saved.json()['status']} by {saved.json()['review']['reviewer']}")


if __name__ == "__main__":
    main()
