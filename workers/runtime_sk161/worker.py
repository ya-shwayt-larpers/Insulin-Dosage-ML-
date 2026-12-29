"""Long-Lived Native Inference Worker for scikit-learn 1.6.1 (svm, nb, knn, rf).
Protocol: Strict JSON-lines over stdin/stdout. Logs strictly to stderr.
Caches verified frozen artifacts once per worker lifetime.
"""
import hashlib, json, math, os, sys, time, warnings
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

RUN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RUN_DIR / "common"))

import joblib
import numpy as np
import pandas as pd
import sklearn

from input_validation import (
    SCHEMA_VERSION,
    ValidationFailure,
    make_error_response,
    parse_json_no_duplicates,
    validate_feature_object,
)
from model_routes import DISPLAY_CLASSES, FEATURE_NAMES, MODEL_ROUTES, PRIVATE_BUNDLE_DIR, PRIVATE_MANIFEST_PATH

RUNTIME_ID = "sk161"
ALLOWED_MODELS = {"svm", "nb", "knn", "rf"}


class CachedModelWorker:
    def __init__(self, bundle_dir: Path, manifest_path: Path):
        self.bundle_dir = bundle_dir
        self.manifest_path = manifest_path
        self.expected_hashes = self._load_manifest_hashes()
        self.cache = {}       # model_id -> {"classifier": obj, "imputer": obj|None, "scaler": obj|None}
        self.load_counts = {} # model_id -> int
        self.load_times = {}  # model_id -> float (ms)

    def _load_manifest_hashes(self):
        data = json.loads(self.manifest_path.read_text(encoding="utf-8-sig"))
        return {a["bundle_relative_path"]: a["sha256"] for a in data["artifacts"]}

    def _verify_and_load(self, rel_path: str):
        full_path = self.bundle_dir / rel_path
        if not full_path.is_file():
            raise ValidationFailure("ARTIFACT_INTEGRITY_ERROR", "Required model artifact is missing.")
        expected = self.expected_hashes.get(rel_path)
        actual = hashlib.sha256(full_path.read_bytes()).hexdigest().lower()
        if not expected or actual != expected:
            raise ValidationFailure("ARTIFACT_INTEGRITY_ERROR", "Artifact SHA-256 verification failed.")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            obj = joblib.load(full_path)
        if w:
            sys.stderr.write(f"[{RUNTIME_ID}] Load warnings ({len(w)}) for {rel_path}\n")
        return obj

    def get_model_bundle(self, model_id: str):
        if model_id in self.cache:
            return self.cache[model_id]
        spec = MODEL_ROUTES[model_id]
        t0 = time.perf_counter()
        clf = self._verify_and_load(spec["classifier_rel"])
        imp = self._verify_and_load(spec["imputer_rel"]) if spec["imputer_rel"] else None
        sc = self._verify_and_load(spec["scaler_rel"]) if spec["scaler_rel"] else None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.cache[model_id] = {"classifier": clf, "imputer": imp, "scaler": sc}
        self.load_counts[model_id] = self.load_counts.get(model_id, 0) + 1
        self.load_times[model_id] = round(elapsed_ms, 3)
        return self.cache[model_id]

    def predict_one(self, request_id: str, model_id: str, ordered_vals: list, feature_source: str, simulation_status: bool):
        if model_id not in ALLOWED_MODELS:
            return make_error_response(request_id, model_id, "INVALID_MODEL_ID", "Model is not assigned to sk161 worker.")
        try:
            bundle = self.get_model_bundle(model_id)
            clf, imp, sc = bundle["classifier"], bundle["imputer"], bundle["scaler"]
            row_vals = [float("nan") if v is None else v for v in ordered_vals]
            X_df = pd.DataFrame([row_vals], columns=FEATURE_NAMES)

            t0 = time.perf_counter()
            X_in = X_df
            if imp is not None:
                X_in = imp.transform(X_in)
            if sc is not None:
                X_in = sc.transform(X_in)
                if hasattr(clf, "feature_names_in_"):
                    X_in = pd.DataFrame(X_in, columns=list(clf.feature_names_in_))

            pred_label = str(clf.predict(X_in)[0])
            if pred_label not in DISPLAY_CLASSES:
                return make_error_response(request_id, model_id, "PREDICTION_ERROR", "Model returned unexpected class label.")

            classes_ = [str(c) for c in clf.classes_]
            raw_p = clf.predict_proba(X_in)[0]
            if len(raw_p) != 3 or len(classes_) != 3:
                return make_error_response(request_id, model_id, "PROBABILITY_VALIDATION_ERROR", "Unexpected probability shape.")

            raw_map = {classes_[i]: float(raw_p[i]) for i in range(3)}
            probs = {lbl: raw_map[lbl] for lbl in DISPLAY_CLASSES}
            for v in probs.values():
                if not math.isfinite(v) or v < -1e-9 or v > 1.0 + 1e-9:
                    return make_error_response(request_id, model_id, "PROBABILITY_VALIDATION_ERROR", "Probability value out of bounds or non-finite.")
            if abs(sum(probs.values()) - 1.0) > 1e-5:
                return make_error_response(request_id, model_id, "PROBABILITY_VALIDATION_ERROR", "Probability sum deviates from 1.0.")

            max_p = max(probs.values())
            tied = sum(1 for v in probs.values() if abs(v - max_p) < 1e-12) > 1
            argmax_label = classes_[int(np.argmax(raw_p))]
            inf_ms = (time.perf_counter() - t0) * 1000.0

            return {
                "schema_version": SCHEMA_VERSION,
                "request_id": request_id,
                "success": True,
                "model_id": model_id,
                "model_name": MODEL_ROUTES[model_id]["display_name"],
                "predicted_class": pred_label,
                "probabilities": probs,
                "predict_vs_argmax_agree": bool(argmax_label == pred_label),
                "probability_tie": bool(tied),
                "inference_time_ms": round(inf_ms, 4),
                "feature_source": feature_source,
                "simulation_status": simulation_status,
            }
        except ValidationFailure as vf:
            return make_error_response(request_id, model_id, vf.error_code, vf.error_message)
        except Exception:
            return make_error_response(request_id, model_id, "PREDICTION_ERROR", "Model inference failed inside sk161 worker.")

    def handle_message(self, raw_line: str):
        req_id = "unknown"
        try:
            msg = parse_json_no_duplicates(raw_line)
            if not isinstance(msg, dict):
                return make_error_response(req_id, None, "INVALID_JSON", "Request message must be a JSON object.")
            req_id = str(msg.get("request_id", "unknown"))
            cmd = msg.get("cmd")

            if cmd == "ready":
                if msg.get("preload", False):
                    for mid in sorted(ALLOWED_MODELS):
                        self.get_model_bundle(mid)
                return {
                    "schema_version": SCHEMA_VERSION,
                    "request_id": req_id,
                    "success": True,
                    "runtime": RUNTIME_ID,
                    "python_version": sys.version.split()[0],
                    "sklearn_version": sklearn.__version__,
                    "loaded_models": sorted(self.cache.keys()),
                    "load_counts": dict(self.load_counts),
                    "load_times_ms": dict(self.load_times),
                }

            if cmd == "shutdown":
                return {"schema_version": SCHEMA_VERSION, "request_id": req_id, "success": True, "runtime": RUNTIME_ID, "shutdown": True}

            if cmd == "predict_one":
                mid = msg.get("model_id")
                ordered = validate_feature_object(
                    msg.get("features"),
                    feature_source=msg.get("feature_source", "synthetic"),
                    simulation_status=msg.get("simulation_status", True),
                )
                return self.predict_one(req_id, mid, ordered, "synthetic", True)

            if cmd == "predict_many":
                mids = msg.get("model_ids", [])
                ordered = validate_feature_object(
                    msg.get("features"),
                    feature_source=msg.get("feature_source", "synthetic"),
                    simulation_status=msg.get("simulation_status", True),
                )
                return {
                    "schema_version": SCHEMA_VERSION,
                    "request_id": req_id,
                    "success": True,
                    "results": [self.predict_one(req_id, m, ordered, "synthetic", True) for m in mids],
                }

            return make_error_response(req_id, None, "WORKER_PROTOCOL_ERROR", "Unsupported worker command.")
        except ValidationFailure as vf:
            return make_error_response(req_id, None, vf.error_code, vf.error_message)
        except Exception:
            return make_error_response(req_id, None, "WORKER_PROTOCOL_ERROR", "Malformed worker request.")


def main():
    bundle_dir = Path(os.environ.get("ISLET_BUNDLE_DIR", str(PRIVATE_BUNDLE_DIR)))
    manifest_path = Path(os.environ.get("ISLET_MANIFEST_PATH", str(PRIVATE_MANIFEST_PATH)))
    worker = CachedModelWorker(bundle_dir, manifest_path)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        resp = worker.handle_message(line)
        sys.stdout.write(json.dumps(resp, allow_nan=False) + "\n")
        sys.stdout.flush()
        if isinstance(resp, dict) and resp.get("shutdown") is True:
            break


if __name__ == "__main__":
    main()
