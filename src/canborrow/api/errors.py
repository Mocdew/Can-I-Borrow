"""Uniform JSON error responses.

The previous handlers returned ``jsonify({"error": str(e)}), 500`` for anything
that went wrong, which turned a validation mistake into a server error and
leaked interpreter detail (file paths, column names, library internals) to the
client. Errors now carry a stable machine-readable code and an appropriate
status, and unexpected exceptions are logged server-side while the client gets
a generic message.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from flask import Flask, current_app, jsonify
from werkzeug.exceptions import HTTPException

from ..predictor import UnknownModelError
from ..schema import ValidationError

LOGGER = logging.getLogger("canborrow.api")


class ApiError(Exception):
    """An error that is safe to describe to the caller."""

    def __init__(
        self,
        message: str,
        status: int = 400,
        code: str = "bad_request",
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code
        self.details = details


def _payload(code: str, message: str, details: Any = None) -> dict[str, Any]:
    body: dict[str, Any] = {"status": "error", "error": {"code": code, "message": message}}
    if details is not None:
        body["error"]["details"] = details
    return body


def register_error_handlers(app: Flask) -> None:
    @app.errorhandler(ValidationError)
    def _validation(exc: ValidationError):
        # 422: the request was well-formed but the applicant data is unusable.
        return jsonify(_payload("validation_failed", "Input validation failed", exc.errors)), 422

    @app.errorhandler(UnknownModelError)
    def _unknown_model(exc: UnknownModelError):
        return jsonify(_payload("unknown_model", str(exc).strip("'"))), 404

    @app.errorhandler(ApiError)
    def _api_error(exc: ApiError):
        return jsonify(_payload(exc.code, exc.message, exc.details)), exc.status

    @app.errorhandler(FileNotFoundError)
    def _no_model(exc: FileNotFoundError):
        return jsonify(_payload("model_unavailable", str(exc))), 503

    @app.errorhandler(HTTPException)
    def _http(exc: HTTPException):
        return (
            jsonify(_payload(exc.name.lower().replace(" ", "_"), exc.description or exc.name)),
            exc.code or 500,
        )

    @app.errorhandler(Exception)
    def _unexpected(exc: Exception):
        incident = uuid.uuid4().hex[:12]
        LOGGER.exception("Unhandled error [incident=%s]", incident)
        if current_app.config.get("EXPOSE_ERRORS"):
            return jsonify(_payload("internal_error", f"{type(exc).__name__}: {exc}")), 500
        return (
            jsonify(
                _payload(
                    "internal_error",
                    f"An unexpected error occurred. Incident reference: {incident}",
                )
            ),
            500,
        )
