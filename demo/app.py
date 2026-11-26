"""Local, read-only demonstration of the selected PaySim XGBoost model."""
from __future__ import annotations

import argparse
import json
import math
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paydev import FEATURES, SEED  # noqa: E402

TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
EXAMPLES = {
    "low": {"step": 1, "type": "PAYMENT", "amount": 9839.64, "oldbalanceOrg": 170136.0, "oldbalanceDest": 0.0},
    "high": {"step": 1, "type": "TRANSFER", "amount": 181.0, "oldbalanceOrg": 181.0, "oldbalanceDest": 0.0},
}


def load_model():
    summary = json.loads((ROOT / "results/metrics/09_experiment_summary.json").read_text(encoding="utf-8"))
    details = json.loads((ROOT / "results/metrics/10_robustness_details.json").read_text(encoding="utf-8"))
    if summary["selected_model"] != "XGBoost" or summary["xgboost_checkpoint"] != "models/robustness/full_features.ubj":
        raise ValueError("The saved selection no longer matches this demo; review the comparison before running.")
    if summary["dataset_sha256"] != details["dataset_sha256"] or details["seed"] != SEED or details["full_features"] != FEATURES:
        raise ValueError("Saved model metadata does not match the final comparison.")
    versions = {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__}
    for name, version in versions.items():
        if details["versions"][name] != version:
            raise ValueError(f"{name} version {version} differs from model version {details['versions'][name]}; use the project environment.")
    preprocessor = joblib.load(ROOT / "models/robustness/full_features_preprocessor.joblib")
    booster = xgboost.XGBClassifier()
    booster.load_model(ROOT / summary["xgboost_checkpoint"])
    if booster.n_features_in_ != len(preprocessor.get_feature_names_out()):
        raise ValueError("The model and preprocessor do not have matching features.")
    return Pipeline([("preprocess", preprocessor), ("classifier", booster)]), float(summary["selected_threshold"])


def validate(data):
    if not isinstance(data, dict) or set(data) != set(FEATURES):
        raise ValueError("Please provide all five transaction fields.")
    if data["type"] not in TYPES:
        raise ValueError("Choose a listed transaction type.")
    clean = {"type": data["type"]}
    for name in ("step", "amount", "oldbalanceOrg", "oldbalanceDest"):
        value = data[name]
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a number.")
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number.") from None
        if not math.isfinite(value) or value < 0 or value > 1e12:
            raise ValueError(f"{name} must be a finite, non-negative number.")
        clean[name] = value
    if not clean["step"].is_integer() or not 1 <= clean["step"] <= 744:
        raise ValueError("The PaySim time step must be a whole number from 1 to 744.")
    clean["step"] = int(clean["step"])
    return clean


def predict(model, threshold, data):
    record = validate(data)
    frame = pd.DataFrame([record], columns=FEATURES)
    with threadpool_limits(limits=2):
        score = float(model.predict_proba(frame)[0, 1])
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise RuntimeError("The model produced an invalid score.")
    return {"score": score, "threshold": threshold, "flagged": bool(score >= threshold)}


def serve(model, threshold, port):
    page = (Path(__file__).parent / "index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, data):
            body = json.dumps(data, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
            elif self.path == "/api/config":
                self.send_json(200, {"threshold": threshold, "examples": EXAMPLES, "types": TYPES})
            else:
                self.send_json(404, {"error": "Not found."})

        def do_POST(self):
            if self.path != "/api/predict":
                self.send_json(404, {"error": "Not found."})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("Invalid request size.")
                payload = json.loads(self.rfile.read(size))
                self.send_json(200, predict(model, threshold, payload))
            except (ValueError, json.JSONDecodeError) as exc:
                self.send_json(400, {"error": str(exc)})

        def log_message(self, _format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Demo ready: http://127.0.0.1:{server.server_port}", flush=True)
    print("Press Ctrl+C in this terminal to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(description="Run the local PaySim model demo.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--check", action="store_true", help="Check the saved model and example inputs without starting the server.")
    args = parser.parse_args()
    model, threshold = load_model()
    if args.check:
        for name, sample in EXAMPLES.items():
            result = predict(model, threshold, sample)
            print(f"{name}: score={result['score']:.6f} threshold={threshold:.6f} flagged={result['flagged']}")
        if predict(model, threshold, EXAMPLES["low"])["flagged"] or not predict(model, threshold, EXAMPLES["high"])["flagged"]:
            raise RuntimeError("Example scores do not fall on opposite sides of the saved threshold.")
        print("Model and demonstration examples verified.")
        return
    serve(model, threshold, args.port)


if __name__ == "__main__":
    main()
