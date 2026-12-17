from flask import Flask
from werkzeug.middleware.proxy_fix import ProxyFix

from config import Config


def create_app(config_class: type = Config) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_class)

    # In production the app runs behind a reverse proxy that terminates HTTPS.
    # This makes Flask build https:// URLs (needed for the Google callback URL).
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

    from app.auth import bp as auth_bp, oauth
    from app.routes import bp as main_bp

    oauth.init_app(app)
    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)

    @app.context_processor
    def inject_site_info():
        keys = ("APP_NAME", "OPERATOR_NAME", "CONTACT_EMAIL", "LEGAL_UPDATED")
        return {k.lower(): app.config[k] for k in keys}

    return app
