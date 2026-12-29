"""Read-Only Byte-Exact Evaluation Service (Phase 4).
Serves Phase 2B team_evaluation.json verbatim without parsing/reserializing or recalculating.
"""
import hashlib
from pathlib import Path
from backend.config import EXPECTED_EVALUATION_SHA256, TEAM_EVALUATION_PATH


class EvaluationService:
    def __init__(self, eval_path: Path = None, expected_sha256: str = EXPECTED_EVALUATION_SHA256):
        self.eval_path = Path(eval_path) if eval_path else TEAM_EVALUATION_PATH
        self.expected_sha256 = expected_sha256
        self._raw_bytes = None
        self._sha256 = None
        self._available = False
        self._error = None
        self.load()

    def load(self):
        try:
            if not self.eval_path.is_file():
                self._available = False
                self._error = "Team evaluation resource is missing."
                return
            data = self.eval_path.read_bytes()
            sha = hashlib.sha256(data).hexdigest().lower()
            if self.expected_sha256 and sha != self.expected_sha256:
                self._available = False
                self._error = "Team evaluation integrity verification failed."
                return
            self._raw_bytes = data
            self._sha256 = sha
            self._available = True
            self._error = None
        except Exception:
            self._available = False
            self._error = "Unable to read team evaluation resource."

    @property
    def is_available(self) -> bool:
        return self._available

    @property
    def sha256(self):
        return self._sha256

    @property
    def byte_length(self) -> int:
        return len(self._raw_bytes) if self._raw_bytes is not None else 0

    def get_raw_bytes(self) -> bytes:
        if not self._available or self._raw_bytes is None:
            raise RuntimeError(self._error or "Evaluation resource unavailable.")
        return self._raw_bytes
