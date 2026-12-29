"""Rule-based decisions (always available, no API key).  OWNER: Jayanth (task J4).

decide(state, previous_status=None) -> list of (tool_name, kwargs)

The agent acts on a CHANGE of status, so a replay of a critical engine does not create a ticket at every cycle.
previous_status = the status at the previous cycle of the same engine (None = first look, e.g. a single scenario test).

    always (valid input)                    -> log_health_status
    status changed into caution             -> + generate_report
    status changed into critical            -> + generate_report + create_maintenance_ticket + send_alert
    status unchanged                        -> log_health_status only
    validation flagged (sensor anomaly)     -> generate_report ("sensor fault"); NO ticket and NO alert for RUL; no RUL is used
    validation rejected                     -> no tool; only an audit entry {"event": "input_rejected", "reason": ...}
"""


def decide(state: dict, previous_status: str | None = None) -> list:
    raise NotImplementedError
