"""Flask application factory.

Changes from the previous single-module server:

* An application factory, so tests build an isolated app instead of importing a
  module-level singleton that loads models and reads a 24 MB CSV at import time.
* CORS restricted to a configured origin list rather than open to every origin.
* The batch endpoint rejects oversized uploads instead of silently truncating to
  the first 500 rows.
* Structured errors; no raw exception text on the wire by default.
* `/health` actually scores a canary record.
"""

from __future__ import annotations

import io
import logging
import os
from typing import Any

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request
from flask_cors import CORS

from .. import config, data, policy
from ..predictor import LoanDefaultPredictor, UnknownModelError
from ..schema import input_contract
from .errors import ApiError, register_error_handlers
from .ratelimit import SlidingWindowLimiter

LOGGER = logging.getLogger("canborrow.api")


class ModelRegistry:
    """Lazily loads the predictor so the app can start and report degraded.

    Previously an import-time failure took the whole process down with a
    traceback and no diagnosis.
    """

    def __init__(self, version: str) -> None:
        self.version = version
        self._predictor: LoanDefaultPredictor | None = None
        self._error: str | None = None

    def get(self) -> LoanDefaultPredictor:
        if self._predictor is None:
            try:
                self._predictor = LoanDefaultPredictor(version=self.version)
                self._error = None
            except Exception as exc:  # noqa: BLE001 - re-raised as an API error
                self._error = str(exc)
                raise
        return self._predictor

    @property
    def error(self) -> str | None:
        return self._error


def _load_reference_data() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample rows and headline statistics for the UI.

    Only the first 5,000 rows are read: the summary is context for the operator,
    not an analytical result, and the previous implementation read the file on
    every process start.
    """
    try:
        frame = pd.read_csv(config.DATA_PATH, nrows=5_000)
    except (OSError, ValueError) as exc:
        LOGGER.warning("Reference dataset unavailable: %s", exc)
        return [], {}

    summary = {
        "total_records_analyzed": int(len(frame)),
        "avg_income": round(float(frame["Income"].mean()), 2),
        "avg_credit_score": round(float(frame["CreditScore"].mean()), 1),
        "avg_interest_rate": round(float(frame["InterestRate"].mean()), 2),
        "avg_loan_amount": round(float(frame["LoanAmount"].mean()), 2),
        "default_rate": round(float(frame[config.TARGET_COLUMN].mean() * 100), 2),
    }
    return data.sample_records(frame), summary


def create_app(serving: config.ServingConfig | None = None) -> Flask:
    settings = serving or config.ServingConfig()

    app = Flask(
        __name__,
        template_folder=str(config.PROJECT_ROOT / "templates"),
        static_folder=str(config.PROJECT_ROOT / "static"),
    )
    app.config["EXPOSE_ERRORS"] = settings.expose_errors
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_BYTES
    # Jinja caches compiled templates and, with debug off, never checks whether
    # the file changed. Opt in during development so an edit to index.html shows
    # up on reload instead of requiring a server restart.
    if os.environ.get("CANBORROW_DEV") == "1":
        app.config["TEMPLATES_AUTO_RELOAD"] = True
        app.jinja_env.auto_reload = True

    if settings.cors_origins:
        CORS(app, resources={r"/api/*": {"origins": list(settings.cors_origins)}})
    else:
        # Same-origin only. The previous `CORS(app)` allowed any site to score
        # applicants through a visitor's browser.
        LOGGER.info("CORS disabled (set CANBORROW_CORS_ORIGINS to allow cross-origin calls)")

    registry = ModelRegistry(settings.model_version)
    limiter = SlidingWindowLimiter(settings.rate_limit_per_minute)
    samples, dataset_summary = _load_reference_data()

    app.extensions["canborrow"] = {"registry": registry, "limiter": limiter}
    register_error_handlers(app)

    def _requested_model(requested: str | None = None) -> str:
        """Resolve the model key for a request.

        An explicitly requested model that is not loaded is a 404. Only the
        configured default falls back, and only to a model that exists - the
        old code substituted one model for another and still reported the
        requested model's name in the response.
        """
        predictor = registry.get()
        if requested:
            if requested not in predictor.bundles:
                raise UnknownModelError(
                    f"Model {requested!r} is not available. "
                    f"Loaded: {', '.join(predictor.model_names)}"
                )
            return requested
        if settings.default_model in predictor.bundles:
            return settings.default_model
        return predictor.model_names[0]

    @app.before_request
    def _rate_limit() -> Response | None:
        if not request.path.startswith("/api/"):
            return None
        client = request.headers.get("X-Forwarded-For", request.remote_addr or "unknown")
        allowed, retry_after = limiter.allow(client.split(",")[0].strip())
        if allowed:
            return None
        response = jsonify(
            {
                "status": "error",
                "error": {"code": "rate_limited", "message": "Too many requests"},
            }
        )
        response.status_code = 429
        response.headers["Retry-After"] = str(retry_after)
        return response

    # ------------------------------------------------------------------ views

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/health")
    def health():
        try:
            report = registry.get().health()
        except Exception as exc:  # noqa: BLE001 - surfaced as a 503 body
            return jsonify({"status": "unavailable", "error": str(exc)}), 503
        return jsonify(report), (200 if report["status"] == "ok" else 503)

    @app.get("/api/contract")
    def contract():
        return jsonify({"status": "success", "fields": input_contract()})

    @app.get("/api/model-info")
    def model_info():
        predictor = registry.get()
        model_key = _requested_model(request.args.get("model"))
        return jsonify(
            {
                "status": "online",
                "active_model": model_key,
                "available_models": predictor.model_names,
                "model_version": predictor.version,
                "model_details": predictor.model_info(model_key),
                "feature_columns": predictor.get_bundle(model_key).feature_names,
                "input_contract": input_contract(),
                "dataset_summary": dataset_summary,
                "excluded_features": {
                    "features": list(policy.EXCLUDED_FROM_MODEL),
                    "reason": "Excluded under Nigerian fair-treatment rules "
                    "(CBN consumer protection, FCCPA 2018, Constitution s.42)",
                },
            }
        )

    @app.get("/api/sample-records")
    def sample_records():
        return jsonify({"status": "success", "count": len(samples), "samples": samples})

    @app.post("/api/predict")
    def predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ApiError("Request body must be a JSON object", 400, "invalid_json")
        predictor = registry.get()
        model_key = _requested_model(payload.get("model_type"))
        result = predictor.predict_single(payload, model_key=model_key)
        return jsonify({"status": "success", "result": result})

    @app.post("/api/predict-batch")
    def predict_batch():
        predictor = registry.get()

        if "file" in request.files:
            upload = request.files["file"]
            if not upload.filename:
                raise ApiError("No file selected", 400, "no_file")
            try:
                text = upload.stream.read().decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ApiError("File must be UTF-8 encoded CSV", 400, "bad_encoding") from exc
            try:
                frame = pd.read_csv(io.StringIO(text))
            except (ValueError, pd.errors.ParserError) as exc:
                raise ApiError(f"Could not parse CSV: {exc}", 400, "bad_csv") from exc
            records = frame.to_dict(orient="records")
            model_key = _requested_model(request.form.get("model_type"))
        else:
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                raise ApiError("Request body must be a JSON object", 400, "invalid_json")
            records = payload.get("records") or []
            model_key = _requested_model(payload.get("model_type"))

        if not records:
            raise ApiError("No records supplied", 400, "empty_batch")
        if len(records) > config.MAX_BATCH_ROWS:
            # Explicit refusal. The old endpoint silently kept the first 500 rows
            # and reported the result as if the whole file had been scored.
            raise ApiError(
                f"Batch of {len(records)} rows exceeds the limit of "
                f"{config.MAX_BATCH_ROWS}. Split the file and retry.",
                413,
                "batch_too_large",
                {"submitted": len(records), "limit": config.MAX_BATCH_ROWS},
            )

        result = predictor.predict_batch(records, model_key=model_key)
        return jsonify({"status": "success", **result})

    @app.get("/api/monitoring/drift")
    def drift():
        predictor = registry.get()
        model_key = _requested_model(request.args.get("model"))
        limit = min(int(request.args.get("limit", 5_000)), 50_000)
        return jsonify(
            {"status": "success", "model": model_key, "drift": predictor.drift(limit, model_key)}
        )

    return app
