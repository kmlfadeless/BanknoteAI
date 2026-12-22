import os

from app import create_app

app = create_app()

if __name__ == "__main__":
    # Local run (e.g. from PyCharm): python wsgi.py
    app.run(host="0.0.0.0", port=int(os.environ.get("APP_PORT", "5000")))  # noqa: S104 (local run only)
