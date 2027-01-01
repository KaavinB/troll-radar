"""The public web app: a JSON API over the live predictions, a static page, and /metrics.

Run with `uv run python -m trollradar.web.app`. It only reads PostgreSQL.
"""

import argparse
import logging
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

from trollradar.facts import FACTS_DIR
from trollradar.live.config import LiveConfig
from trollradar.live.store import PostgresStore, PredictionStore
from trollradar.web import queries

STATIC_DIR = Path(__file__).resolve().parent / "static"
SVG = "image/svg+xml"

log = logging.getLogger(__name__)


class _StoreCollector(Collector):
    """Reads the live summary fresh on every scrape."""

    def __init__(self, app: FastAPI):
        self._app = app

    def collect(self) -> Iterator[GaugeMetricFamily]:
        up = GaugeMetricFamily("trollradar_web_db_up", "1 if the last database read worked")
        try:
            store = self._app.state.store
            summary = store.live_summary()
            last = queries.last_prediction_at(store)
        except Exception:
            log.exception("database read for /metrics failed")
            up.add_metric([], 0.0)
            yield up
            return
        up.add_metric([], 1.0)
        yield up
        for name, text in (
            ("predictions", "Scored edits stored"),
            ("flagged", "Scored edits above the flag cut-off"),
            ("outcomes", "Edits with a settled outcome"),
            ("junk", "Edits undone by someone else within 48 hours"),
            ("rival_scored", "Edits scored by Wikipedia's AI"),
        ):
            yield GaugeMetricFamily(f"trollradar_web_{name}", text, value=summary[name])
        if summary["median_latency_ms"] is not None:
            yield GaugeMetricFamily(
                "trollradar_web_median_latency_ms",
                "Median milliseconds from save to score",
                value=summary["median_latency_ms"],
            )
        if last is not None:
            yield GaugeMetricFamily(
                "trollradar_web_freshness_seconds",
                "Seconds since the newest prediction",
                value=max(time.time() - last, 0.0),
            )


def create_app(
    store: PredictionStore | None = None,
    *,
    config: LiveConfig | None = None,
    facts_dir: Path | None = None,
) -> FastAPI:
    """With no store given, opens PostgreSQL from `config` while the app runs."""
    config = config or LiveConfig()
    facts_dir = facts_dir or FACTS_DIR

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if store is not None:
            app.state.store = store
            yield
            return
        with PostgresStore(config.postgres_dsn) as opened:
            opened.ensure_schema()
            app.state.store = opened
            yield

    app = FastAPI(title="Troll Radar", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.store = store

    registry = CollectorRegistry()
    requests = Counter(
        "trollradar_web_requests",
        "HTTP requests served",
        ["method", "route", "status"],
        registry=registry,
    )
    latency = Histogram(
        "trollradar_web_request_seconds", "Time to serve a request", ["route"], registry=registry
    )
    registry.register(_StoreCollector(app))

    @app.middleware("http")
    async def measure(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        route = getattr(request.scope.get("route"), "path", None)
        if route is None:
            route = "/static" if request.url.path.startswith("/static/") else "unmatched"
        requests.labels(request.method, route, str(response.status_code)).inc()
        latency.labels(route).observe(time.perf_counter() - started)
        return response

    def current_store(request: Request) -> PredictionStore:
        return request.app.state.store

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon() -> FileResponse:
        return FileResponse(STATIC_DIR / "favicon.svg", media_type=SVG)

    @app.get("/og-image.svg", include_in_schema=False)
    def og_image() -> FileResponse:
        return FileResponse(STATIC_DIR / "og-image.svg", media_type=SVG)

    @app.get("/api/health")
    def health(request: Request) -> JSONResponse:
        db = current_store(request)
        try:
            summary = db.live_summary()
            last = queries.last_prediction_at(db)
        except Exception:
            log.exception("health check could not read the database")
            return JSONResponse({"status": "unavailable"}, status_code=503)
        return JSONResponse(
            {
                "status": "ok",
                "predictions": int(summary["predictions"]),
                "last_prediction_at": last,
                "freshness_seconds": None if last is None else round(time.time() - last, 1),
            }
        )

    @app.get("/api/queue")
    def queue(
        request: Request,
        sort: queries.Sort = "views_at_risk",
        flagged: bool = True,
        view: queries.View | None = None,
        q: str = Query("", max_length=200),
        limit: int = Query(50, ge=1, le=200),
    ) -> dict:
        items = queries.queue_items(
            current_store(request),
            sort=sort,
            flagged_only=flagged,
            view=view,
            query=q,
            limit=limit,
            flag_cutoff=config.flag_cutoff,
            rival_flag_cutoff=config.rival_flag_cutoff,
        )
        return {
            "items": items,
            "sort": sort,
            "view": view or ("flagged" if flagged else "all"),
            "flagged_only": flagged,
            "query": q.strip(),
        }

    @app.get("/api/edits/{rev_id:int}")
    def edit(request: Request, rev_id: int) -> dict:
        detail = queries.edit_detail(
            current_store(request), rev_id, rival_flag_cutoff=config.rival_flag_cutoff
        )
        if detail is None:
            raise HTTPException(status_code=404, detail="No scored edit has that revision id")
        return detail

    @app.get("/api/scoreboard")
    def scoreboard(request: Request) -> dict:
        return {
            "live": queries.live_scoreboard(
                current_store(request),
                flag_cutoff=config.flag_cutoff,
                rival_flag_cutoff=config.rival_flag_cutoff,
            ),
            "backtest": queries.backtest_scoreboard(facts_dir),
        }

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(create_app(config=LiveConfig.from_env()), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
