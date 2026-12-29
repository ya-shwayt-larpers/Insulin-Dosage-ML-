"""Local Multi-Environment Inference Coordinator (Phase 2B).
Manages two long-lived native worker processes (sk161 & sk190) over strict JSON stdin/stdout.
Supports readiness, predict_one, predict_all, timeout handling, partial availability, and clean shutdown.
"""
import json, os, queue, subprocess, threading, time, uuid
from pathlib import Path

from input_validation import (
    SCHEMA_VERSION,
    ValidationFailure,
    make_error_response,
    parse_json_no_duplicates,
    validate_feature_object,
    validate_model_id,
)
from model_routes import MODEL_ROUTES, RUN_DIR, RUNTIME_MODELS, VENV_SK161_PY, VENV_SK190_PY


class WorkerHandle:
    def __init__(self, runtime_id: str, python_exe: str, script_path: Path, env_overrides=None):
        self.runtime_id = runtime_id
        self.python_exe = str(python_exe)
        self.script_path = Path(script_path)
        self.env_overrides = env_overrides or {}
        self.proc = None
        self._out_q = queue.Queue()
        self._reader_thread = None
        self._lock = threading.Lock()

    def start(self):
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.update(self.env_overrides)
        self.proc = subprocess.Popen(
            [self.python_exe, "-B", str(self.script_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self._out_q = queue.Queue()
        self._reader_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader_thread.start()

    def _read_stdout(self):
        try:
            for line in self.proc.stdout:
                self._out_q.put(line)
        except Exception:
            pass
        finally:
            self._out_q.put(None)

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def send(self, payload: dict, timeout_sec: float = 15.0) -> dict:
        with self._lock:
            req_id = payload.get("request_id", "unknown")
            if not self.is_alive():
                return make_error_response(req_id, payload.get("model_id"), "WORKER_UNAVAILABLE", f"Worker {self.runtime_id} is not running.")
            try:
                line = json.dumps(payload, allow_nan=False) + "\n"
                self.proc.stdin.write(line)
                self.proc.stdin.flush()
            except Exception:
                return make_error_response(req_id, payload.get("model_id"), "WORKER_UNAVAILABLE", f"Failed to write request to worker {self.runtime_id}.")
            try:
                resp_line = self._out_q.get(timeout=timeout_sec)
            except queue.Empty:
                return make_error_response(req_id, payload.get("model_id"), "WORKER_TIMEOUT", f"Worker {self.runtime_id} exceeded timeout.")
            if resp_line is None:
                return make_error_response(req_id, payload.get("model_id"), "WORKER_UNAVAILABLE", f"Worker {self.runtime_id} terminated unexpectedly.")
            try:
                return json.loads(resp_line)
            except Exception:
                return make_error_response(req_id, payload.get("model_id"), "WORKER_PROTOCOL_ERROR", f"Worker {self.runtime_id} returned invalid JSON.")

    def shutdown(self, timeout_sec: float = 5.0):
        if not self.is_alive():
            return
        try:
            self.send({"cmd": "shutdown", "request_id": "shutdown"}, timeout_sec=2.0)
            self.proc.wait(timeout=timeout_sec)
        except Exception:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2.0)
            except Exception:
                self.proc.kill()
        finally:
            for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                try:
                    if pipe:
                        pipe.close()
                except Exception:
                    pass


class LocalInferenceCoordinator:
    def __init__(self, env_overrides=None, sk161_script=None, sk190_script=None, sk190_py=None):
        self.workers = {
            "sk161": WorkerHandle("sk161", VENV_SK161_PY, sk161_script or (RUN_DIR / "runtime_sk161" / "worker.py"), env_overrides),
            "sk190": WorkerHandle("sk190", sk190_py or VENV_SK190_PY, sk190_script or (RUN_DIR / "runtime_sk190" / "worker.py"), env_overrides),
        }

    def start(self, preload: bool = True, timeout_sec: float = 30.0) -> dict:
        for w in self.workers.values():
            w.start()
        return self.readiness(preload=preload, timeout_sec=timeout_sec)

    def readiness(self, preload: bool = False, timeout_sec: float = 30.0) -> dict:
        req_id = f"ready-{uuid.uuid4().hex[:8]}"
        out = {}
        for rid, w in self.workers.items():
            out[rid] = w.send({"cmd": "ready", "request_id": req_id, "preload": preload}, timeout_sec=timeout_sec)
        return out

    def predict_one(self, model_id, features, request_id: str = None, feature_source: str = "synthetic", simulation_status: bool = True, timeout_sec: float = 15.0) -> dict:
        req_id = request_id or f"req-{uuid.uuid4().hex[:8]}"
        try:
            mid = validate_model_id(model_id)
            if isinstance(features, str):
                features = parse_json_no_duplicates(features)
            validate_feature_object(features, feature_source=feature_source, simulation_status=simulation_status)
        except ValidationFailure as vf:
            return make_error_response(req_id, model_id if isinstance(model_id, str) else None, vf.error_code, vf.error_message)

        rt = MODEL_ROUTES[mid]["runtime"]
        return self.workers[rt].send({
            "cmd": "predict_one",
            "request_id": req_id,
            "model_id": mid,
            "features": features,
            "feature_source": feature_source,
            "simulation_status": simulation_status,
        }, timeout_sec=timeout_sec)

    def predict_all(self, features, model_ids=None, request_id: str = None, feature_source: str = "synthetic", simulation_status: bool = True, timeout_sec: float = 15.0) -> dict:
        t0 = time.perf_counter()
        req_id = request_id or f"batch-{uuid.uuid4().hex[:8]}"
        requested = list(model_ids) if model_ids is not None else ["lr", "svm", "dt", "nb", "knn", "rf"]

        # Validate feature payload once before dispatching
        try:
            if isinstance(features, str):
                features = parse_json_no_duplicates(features)
            validate_feature_object(features, feature_source=feature_source, simulation_status=simulation_status)
            for m in requested:
                validate_model_id(m)
        except ValidationFailure as vf:
            err_items = [make_error_response(req_id, m if isinstance(m, str) else None, vf.error_code, vf.error_message) for m in requested]
            return {
                "schema_version": SCHEMA_VERSION,
                "request_id": req_id,
                "operation": "predict_all",
                "status": "error",
                "requested_models": [m for m in requested if m in MODEL_ROUTES] or ["lr"],
                "succeeded_count": 0,
                "failed_count": len(err_items),
                "total_time_ms": round((time.perf_counter() - t0) * 1000.0, 4),
                "feature_source": "synthetic",
                "simulation_status": True,
                "results": err_items,
            }

        by_rt = {"sk161": [m for m in requested if MODEL_ROUTES[m]["runtime"] == "sk161"],
                 "sk190": [m for m in requested if MODEL_ROUTES[m]["runtime"] == "sk190"]}

        result_map = {}
        for rt, mids in by_rt.items():
            if not mids:
                continue
            resp = self.workers[rt].send({
                "cmd": "predict_many",
                "request_id": req_id,
                "model_ids": mids,
                "features": features,
                "feature_source": feature_source,
                "simulation_status": simulation_status,
            }, timeout_sec=timeout_sec)
            if resp.get("success") and isinstance(resp.get("results"), list):
                for item in resp["results"]:
                    result_map[item["model_id"]] = item
            else:
                ec = resp.get("error_code", "WORKER_UNAVAILABLE")
                em = resp.get("error_message", f"Worker {rt} unavailable.")
                for m in mids:
                    result_map[m] = make_error_response(req_id, m, ec, em)

        ordered_results = [result_map[m] for m in requested]
        succ = sum(1 for r in ordered_results if r.get("success") is True)
        fail = len(ordered_results) - succ
        status = "ok" if fail == 0 else ("partial" if succ > 0 else "error")

        return {
            "schema_version": SCHEMA_VERSION,
            "request_id": req_id,
            "operation": "predict_all",
            "status": status,
            "requested_models": requested,
            "succeeded_count": succ,
            "failed_count": fail,
            "total_time_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            "feature_source": "synthetic",
            "simulation_status": True,
            "results": ordered_results,
        }

    def shutdown(self):
        for w in self.workers.values():
            w.shutdown()

    def __enter__(self):
        self.start(preload=True)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()
