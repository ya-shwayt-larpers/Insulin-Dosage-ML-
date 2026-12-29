"""Structured Validation & Preparation Exceptions (Phase 3)."""


class InputPreparationError(Exception):
    def __init__(self, error_code: str, error_message: str, field: str = None):
        super().__init__(error_message)
        self.error_code = error_code
        self.error_message = error_message
        self.field = field

    def to_dict(self, request_id: str = "unknown", model_id=None) -> dict:
        out = {
            "schema_version": "3.0",
            "request_id": str(request_id or "unknown"),
            "success": False,
            "model_id": model_id if (isinstance(model_id, str) or model_id is None) else None,
            "error_code": self.error_code,
            "error_message": str(self.error_message)[:300],
        }
        if self.field is not None:
            out["field"] = self.field
        return out
