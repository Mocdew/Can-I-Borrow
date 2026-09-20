"""WSGI entry point.

    gunicorn 'app:app'          # Linux / macOS
    waitress-serve --port=5000 app:app

Kept at the project root so existing deployment commands keep working. The
application itself lives in `canborrow.api.app`; this module only builds it.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from canborrow.api.app import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    # Development only, and explicitly bound to the loopback interface.
    # The previous `app.run(host="0.0.0.0", debug=True)` exposed the Werkzeug
    # debugger - a remote code execution console - on every interface.
    app.run(host="127.0.0.1", port=5000, debug=False)
