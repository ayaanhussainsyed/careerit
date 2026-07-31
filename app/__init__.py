"""Application factory.

Keeps global state out of import scope: the app, its config, extensions and
blueprints are all wired inside `create_app()` so the app is testable and can be
instantiated with different configs.
"""
import os

from flask import Flask, redirect, render_template, session, url_for

from app.cli import register_cli
from app.extensions import init_supabase
from config import get_config


def create_app(config_name: str | None = None) -> Flask:
    app = Flask(__name__)
    config = get_config(config_name)
    config.validate()  # production refuses to boot on a placeholder SECRET_KEY
    app.config.from_object(config)

    # Extensions
    init_supabase(app)

    # Blueprints (imported here to avoid circular imports at module load)
    from app.auth import bp as auth_bp
    from app.infer import bp as infer_bp
    from app.onboarding import bp as onboarding_bp
    from app.profile import bp as profile_bp
    from app.sources import bp as sources_bp
    from app.you import bp as you_bp

    app.register_blueprint(auth_bp, url_prefix="/auth")
    app.register_blueprint(you_bp)
    app.register_blueprint(onboarding_bp)
    app.register_blueprint(sources_bp)
    app.register_blueprint(profile_bp)
    app.register_blueprint(infer_bp)

    register_cli(app)

    from packages.graph.cli import register_cli as register_graph_cli
    from packages.graph.migrate import register_cli as register_db_cli
    from packages.inference.cli import register_cli as register_inference_cli
    from packages.ingest.cli import register_cli as register_ingest_cli

    register_db_cli(app)
    register_graph_cli(app)
    register_ingest_cli(app)
    register_inference_cli(app)

    @app.route("/")
    def index():
        # Signed-in users go straight to work; everyone else gets the landing.
        if session.get("user"):
            return redirect(url_for("you.index"))
        return render_template("landing.html")

    @app.context_processor
    def inject_current_user():
        """Expose the signed-in user to every template as `current_user`."""
        return {"current_user": session.get("user")}

    @app.url_defaults
    def version_static(endpoint, values):
        """Stamp every static URL with its file's mtime.

        Without it a browser holds `infer.js` from its heuristic cache and keeps
        running yesterday's script against today's server — which presents as a
        bug that is fixed in the repository and still broken on screen, and
        costs an hour before anybody thinks to hard-reload.

        Done here rather than in the templates so it cannot be forgotten on the
        next `url_for('static', …)`; a cache-busting scheme applied to four of
        five assets is no scheme at all. `os.stat` is cheap and the dev server
        is the only place this runs hot — in production the same value is stable
        for the life of the deploy, which is exactly what a cache wants.
        """
        if endpoint != "static" or "filename" not in values:
            return
        try:
            path = os.path.join(app.static_folder, values["filename"])
            values["v"] = int(os.stat(path).st_mtime)
        except OSError:
            # A missing file is a 404 the browser should see plainly, not a
            # crash inside URL building for every page that references it.
            pass

    return app
