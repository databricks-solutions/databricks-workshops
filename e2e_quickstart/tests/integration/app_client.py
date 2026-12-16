"""Tiny client for exercising the deployed Ops Console API with your CLI OAuth token (used by integration tests).

  uv run --no-sync python tests/integration/app_client.py -p <profile> --app e2e-quickstart-ops race
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time

import httpx


class AppClient:
    def __init__(self, profile: str, app: str):
        tok = json.loads(subprocess.run(["databricks", "auth", "token", "-p", profile], capture_output=True,
                                        text=True, check=True).stdout)["access_token"]
        url = json.loads(subprocess.run(["databricks", "apps", "get", app, "-p", profile, "-o", "json"],
                                        capture_output=True, text=True, check=True).stdout)["url"]
        self.http = httpx.Client(base_url=url, headers={"Authorization": f"Bearer {tok}"}, timeout=120)

    def get(self, path: str):
        r = self.http.get(path)
        r.raise_for_status()
        return r.json()

    def task(self, path: str, body: dict, timeout_s: float = 180):
        t = self.http.post(path, json=body)
        t.raise_for_status()
        t = t.json()
        if "id" not in t or t.get("status") != "running":
            return t
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            time.sleep(2)
            t = self.get(f"/api/tasks/{t['id']}")
            if t.get("status") != "running":
                return t
        raise TimeoutError(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--profile", required=True)
    ap.add_argument("--app", default="launchpad-ops")
    ap.add_argument("what", choices=["race", "bench", "order", "assistant", "genie", "fit", "all"])
    a = ap.parse_args()
    c = AppClient(a.profile, a.app)
    todo = ["race", "bench", "order", "assistant", "genie", "fit"] if a.what == "all" else [a.what]
    for w in todo:
        t0 = time.time()
        if w in ("race", "bench"):
            cid = c.get("/api/race/sample")["customer_ids"][0]
            res = c.task("/api/race/run" if w == "race" else "/api/race/bench",
                         {"customer_id": cid} if w == "race" else {"n": 25})
        elif w == "order":
            cat = c.get("/api/orders/catalog")
            def first_id(k):
                v = (cat.get(k) or [None])[0]
                return v if isinstance(v, str) else (v or {}).get(k[:-1] + "_id") or (v or {}).get("id")
            body = {"customer_id": first_id("customers"), "product_id": first_id("products"),
                    "store_id": first_id("stores"), "quantity": 1}
            r = c.http.post("/api/orders", json=body)
            res = {"request": body, "status_code": r.status_code, "body": r.json() if "json" in r.headers.get("content-type", "") else r.text[:300]}
        elif w == "assistant":
            res = c.task("/api/ai/assistant", {"question": "Which 3 product categories had the most net revenue in the last 7 days? Use the data."})
        elif w == "genie":
            res = c.task("/api/ai/genie", {"question": "How many high churn-risk customers do we have in each region?"}, timeout_s=240)
        else:
            res = c.get("/api/fit")
        print(f"\n===== {w} ({time.time() - t0:.1f}s)\n" + json.dumps(res, indent=1, default=str)[:2500])


if __name__ == "__main__":
    main()
