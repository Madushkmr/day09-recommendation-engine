"""argparse CLI for the recommendation engine pipeline."""
import argparse
import json
import sys

from . import pipeline


def cmd_ingest(args):
    result = pipeline.ingest()
    print(json.dumps(result, indent=2))


def cmd_recommend(args):
    result = pipeline.run_recommendation_pass(k=args.k, cold_start_threshold=args.cold_start_threshold)
    print(json.dumps(result, indent=2))


def cmd_report(args):
    result = pipeline.report(run_id=args.run_id)
    if result is None:
        print("No runs found. Run `recommend` first.", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(result, indent=2, default=str))


def cmd_history(args):
    print(json.dumps(pipeline.history(), indent=2, default=str))


def cmd_serve(args):
    from .server import create_app
    app = create_app()
    app.run(host="0.0.0.0", port=args.port, debug=False)


def main():
    parser = argparse.ArgumentParser(description="BI recommendation engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="Load products/users/interactions CSVs into SQLite").set_defaults(func=cmd_ingest)

    p_recommend = sub.add_parser("recommend", help="Run a full scoring pass: route users, recommend, evaluate")
    p_recommend.add_argument("--k", type=int, default=5, help="Number of recommendations per user")
    p_recommend.add_argument("--cold-start-threshold", type=int, default=5,
                              help="Min interactions required before trusting collaborative filtering")
    p_recommend.set_defaults(func=cmd_recommend)

    p_report = sub.add_parser("report", help="Print a summary of a run (defaults to latest)")
    p_report.add_argument("--run-id", type=int, default=None)
    p_report.set_defaults(func=cmd_report)

    sub.add_parser("history", help="Print metric trend across all runs").set_defaults(func=cmd_history)

    p_serve = sub.add_parser("serve", help="Launch the REST API + dashboard")
    p_serve.add_argument("--port", type=int, default=5099)
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
