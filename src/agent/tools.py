"""The ONLY actions the agent may take. All are SIMULATED (they write files in outputs/).  OWNER: Jayanth (task J4).

Every tool appends one JSON line to outputs/audit_log.jsonl: {"time", "tool", "engine_id", "args", "result"}.
"""


def log_health_status(engine_id: int, rul: float, status: str) -> dict:
    """Append the status to outputs/health_log.csv."""
    raise NotImplementedError


def generate_report(engine_id: int, state: dict) -> dict:
    """Write outputs/reports/engine_<id>_cycle_<c>.md : plain-language explanation (RUL, status, strongest branch by alpha, 3 sensors with the largest drift, advice)."""
    raise NotImplementedError


def create_maintenance_ticket(engine_id: int, urgency: str, reason: str) -> dict:
    """Append a row to outputs/tickets.csv with a new ticket id (TCK-0001, ...)."""
    raise NotImplementedError


def send_alert(engine_id: int, message: str, channel: str = "app") -> dict:
    """Simulated alert: write outputs/alerts.csv (channel: app | email | sms). Never contacts any real service."""
    raise NotImplementedError
