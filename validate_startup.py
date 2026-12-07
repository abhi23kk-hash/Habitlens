"""Validate critical startup and model artifacts."""
import sys

import server


def main() -> int:
    server.init_db()

    required = [
        server.DB,
        "artifacts/stress_xgb.joblib",
        "artifacts/stress_metrics.json",
        "data/sleep_health_prepared.csv",
    ]
    missing = [path for path in required if not __import__("pathlib").Path(path).exists()]
    if missing:
        print("Missing startup artifacts:")
        for path in missing:
            print(f"  - {path}")
        return 1

    try:
        server.explain_model.load_pipeline()
        server.explain_model.load_metrics()
    except Exception as error:
        print(f"Model validation failed: {error}")
        return 1

    print("Startup validation passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
