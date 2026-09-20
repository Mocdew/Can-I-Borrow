"""Local development launcher.

    python run_app.py

Serves through waitress when it is installed, falling back to the Flask
development server. Binds to loopback: this process holds a credit model and
has no authentication in front of it.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from canborrow import bundle  # noqa: E402
from canborrow.api.app import create_app  # noqa: E402

HOST = "127.0.0.1"
PORT = 5000


def open_browser() -> None:
    time.sleep(1.2)
    webbrowser.open(f"http://{HOST}:{PORT}")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(name)s: %(message)s")

    try:
        version = bundle.resolve_version("latest")
        models = ", ".join(bundle.available_models(version)) or "none"
    except FileNotFoundError:
        version, models = "none", "none"

    print("\n" + "=" * 68)
    print("  Can I borrow.ai - Loan Default Risk Engine")
    print(f"  Model version : {version}")
    print(f"  Models loaded : {models}")
    print(f"  URL           : http://{HOST}:{PORT}")
    if version == "none":
        print("\n  No trained models found. Build them with:")
        print("      python -m canborrow.training.train --promote")
    print("=" * 68 + "\n")

    app = create_app()
    threading.Thread(target=open_browser, daemon=True).start()

    try:
        from waitress import serve

        serve(app, host=HOST, port=PORT, threads=8)
    except ImportError:
        logging.warning("waitress not installed; using the Flask development server")
        app.run(host=HOST, port=PORT, debug=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
