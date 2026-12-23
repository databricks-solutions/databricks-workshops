"""Quickstart Ops Console — FastAPI backend + prebuilt React SPA (frontend/dist).

Run locally:  LP_MOCK=1 uvicorn app:app --port 8000
In Databricks Apps: see app.yaml (uvicorn on port 8000).
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from server import activity, ai, insights, lakebase, orders, race, tasks, traffic, zerobus
from server import state as state_mod
from server.config import settings
from server.dbx import DbxError

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per HTTP call is too noisy for /logz
log = logging.getLogger("launchpad.app")

DIST = Path(__file__).parent / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_: FastAPI):
    s = settings()
    log.info("starting %s (mock=%s, in_app=%s, catalog=%s, schema=%s, sql=%s, rt=%s, pg=%s)", s.app_name, s.mock,
             s.in_app, s.catalog, s.schema, s.sql_warehouse_id, s.rt_warehouse_id, bool(s.pg_host or not s.in_app))
    if s.mock:
        lakebase.bootstrap()  # sets the mock status
    else:
        lakebase.bootstrap_async()
    activity.start_watchdog()
    traffic.start()  # steady pace only: store orders during store hours
    yield


app = FastAPI(title="Quickstart Ops Console", lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json")
app.add_middleware(GZipMiddleware, minimum_size=1024)


def _user(request: Request) -> dict:
    h = request.headers
    return {"email": h.get("x-forwarded-email"), "name": h.get("x-forwarded-preferred-username"),
            "id": h.get("x-forwarded-user")}


@app.middleware("http")
async def track_activity(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/") and path != "/api/health":
        s = settings()
        # In Databricks Apps only proxied user requests carry identity headers; probes don't count as activity.
        if not s.in_app or request.headers.get("x-forwarded-email") or request.headers.get("x-forwarded-user"):
            activity.touch()
    return await call_next(request)


@app.exception_handler(ValueError)
async def _value_error(_: Request, exc: ValueError):
    return JSONResponse({"error": str(exc)}, status_code=400)


@app.exception_handler(DbxError)
async def _dbx_error(_: Request, exc: DbxError):
    code = 403 if exc.forbidden else 502
    return JSONResponse({"error": str(exc)[:600], "code": exc.code}, status_code=code)


# ---- meta ---------------------------------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/config")
def config(request: Request):
    return insights.ui_config(_user(request))


@app.get("/api/activity")
def activity_info():
    return {**activity.summary(), "lakebase": dict(lakebase.status), "zerobus": zerobus.describe(),
            "traffic": traffic.summary()}


@app.get("/api/tasks/{task_id}")
def task_status(task_id: str):
    t = tasks.get(task_id)
    if not t:
        raise HTTPException(404, "unknown task (the app may have restarted)")
    return t.to_dict()


def _start(kind: str, fn) -> dict:
    try:
        return tasks.start(kind, fn).to_dict()
    except RuntimeError as exc:
        raise HTTPException(429, str(exc)) from exc


# ---- Mission Control ----------------------------------------------------------------------------------------
@app.get("/api/mission")
def mission(refresh: bool = False):
    return insights.mission(force=refresh)


@app.get("/api/spend")
def spend(refresh: bool = False):
    return insights.spend(force=refresh)


@app.get("/api/dashboards")
def dashboards():
    return {"dashboards": insights.dashboards()}


@app.get("/api/warehouses")
def warehouses():
    return insights.warehouses_summary()


# ---- Latency race -------------------------------------------------------------------------------------------
class RaceBody(BaseModel):
    customer_id: str | None = None


class BenchBody(BaseModel):
    n: int = Field(25, ge=5, le=50)


@app.get("/api/race/status")
def race_status():
    return race.engines_status()


@app.get("/api/race/sample")
def race_sample(n: int = 1):
    return {"customer_ids": race.sample_ids(max(1, min(n, 25)))}


@app.get("/api/customers/search")
def customer_search(q: str = ""):
    return {"results": race.search(q[:60])}


@app.post("/api/race/run")
def race_run(body: RaceBody):
    cid = race.valid_id(body.customer_id) if body.customer_id else race.sample_ids(1)[0]
    return _start("race", lambda t: race.run_race(t, cid))


@app.post("/api/race/bench")
def race_bench(body: BenchBody):
    if tasks.running("bench"):
        raise HTTPException(409, "A benchmark is already running")
    return _start("bench", lambda t: race.run_bench(t, body.n))


# ---- Live orders --------------------------------------------------------------------------------------------
class OrderBody(BaseModel):
    customer_id: str
    product_id: str
    store_id: str
    quantity: int = Field(1, ge=1, le=20)


class SimBody(BaseModel):
    count: int = Field(20, ge=1, le=50)
    seconds: float = Field(30, ge=5, le=120)


@app.get("/api/orders/catalog")
def orders_catalog():
    cat = orders.catalog()
    return {**cat, "customers": race.sample_ids(12)}


@app.get("/api/orders/recent")
def orders_recent(limit: int = 20):
    return orders.recent(max(1, min(limit, 100)))


@app.post("/api/orders")
def place_order(body: OrderBody):
    return orders.place(body.customer_id, body.product_id, body.store_id, body.quantity)


@app.post("/api/orders/simulate")
def simulate(body: SimBody):
    if tasks.running("simulate"):
        raise HTTPException(409, "A traffic simulation is already running")
    return _start("simulate", lambda t: orders.simulate(t, body.count, body.seconds))


# ---- Ask AI -------------------------------------------------------------------------------------------------
class AssistantBody(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    history: list[dict] = Field(default_factory=list)


class GenieBody(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    conversation_id: str | None = None


@app.post("/api/ai/assistant")
def assistant(body: AssistantBody):
    return _start("assistant", lambda t: ai.run_assistant(t, body.history, body.question))


@app.post("/api/ai/genie")
def genie(body: GenieBody):
    space = state_mod.genie_space_id() if not settings().mock else "mock-space"
    if not space:
        raise HTTPException(404, "No Genie space yet: the launch job creates it after the gold tables exist")
    return _start("genie", lambda t: ai.run_genie(t, space, body.question, body.conversation_id))


# ---- Warehouse Fit ------------------------------------------------------------------------------------------
@app.get("/api/fit")
def fit(refresh: bool = False):
    return {**insights.fit(force=refresh), "active_run": insights.fit_active_run()}


@app.post("/api/fit/run")
def fit_run():
    return insights.fit_run_now()


@app.get("/api/fit/run/{run_id}")
def fit_run_status(run_id: int):
    return insights.fit_run_status(run_id)


# ---- SPA ----------------------------------------------------------------------------------------------------
if (DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")


@app.get("/api/{rest:path}", include_in_schema=False)
def api_404(rest: str):
    raise HTTPException(404, f"unknown API route /api/{rest}")


@app.get("/{full_path:path}", include_in_schema=False)
def spa(full_path: str):
    candidate = (DIST / full_path).resolve()
    if full_path and candidate.is_file() and DIST.resolve() in candidate.parents:
        return FileResponse(candidate)
    index = DIST / "index.html"
    if index.is_file():
        return FileResponse(index, headers={"Cache-Control": "no-cache"})
    return Response("The UI bundle for this deployment is missing. Redeploy the app, or see the app README.",
                    media_type="text/plain", status_code=503)
