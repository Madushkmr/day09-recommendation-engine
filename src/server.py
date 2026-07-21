"""Flask REST API + dashboard for the recommendation engine."""
import json
import os

from flask import Flask, jsonify, render_template, request

from . import db, pipeline

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TEMPLATE_DIR = os.path.join(_PROJECT_ROOT, "templates")


def create_app():
    app = Flask(__name__, template_folder=_TEMPLATE_DIR)

    @app.route("/api/health")
    def health():
        db.init_db()
        with db.get_conn() as conn:
            n_users = len(db.fetch_all_users(conn))
            n_products = len(db.fetch_all_products(conn))
            latest = db.latest_run(conn)
        return jsonify({
            "status": "ok",
            "n_users": n_users,
            "n_products": n_products,
            "latest_run_id": latest["run_id"] if latest else None,
        })

    @app.route("/api/ingest", methods=["POST"])
    def api_ingest():
        return jsonify(pipeline.ingest())

    @app.route("/api/recommend", methods=["POST"])
    def api_recommend():
        payload = request.get_json(silent=True) or {}
        k = int(payload.get("k", 5))
        threshold = int(payload.get("cold_start_threshold", 5))
        try:
            result = pipeline.run_recommendation_pass(k=k, cold_start_threshold=threshold)
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(result)

    @app.route("/api/report")
    def api_report():
        run_id = request.args.get("run_id", type=int)
        result = pipeline.report(run_id=run_id)
        if result is None:
            return jsonify({"error": "no runs found"}), 404
        return jsonify(json.loads(json.dumps(result, default=str)))

    @app.route("/api/history")
    def api_history():
        return jsonify(pipeline.history())

    @app.route("/api/recommendations/<int:user_id>")
    def api_user_recommendations(user_id):
        run_id = request.args.get("run_id", type=int)
        with db.get_conn() as conn:
            run = db.get_run(conn, run_id) if run_id else db.latest_run(conn)
            if not run:
                return jsonify({"error": "no runs found"}), 404
            recs = db.get_recommendations_for_run(conn, run["run_id"], user_id=user_id)
            products = {p["product_id"]: p for p in db.fetch_all_products(conn)}
        enriched = [
            {**r, "name": products.get(r["product_id"], {}).get("name"),
             "category": products.get(r["product_id"], {}).get("category")}
            for r in recs
        ]
        return jsonify({"run_id": run["run_id"], "user_id": user_id, "recommendations": enriched})

    @app.route("/")
    def dashboard():
        return render_template("dashboard.html")

    return app


if __name__ == "__main__":
    create_app().run(debug=True, port=5099)
