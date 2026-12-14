"""Server-derived operator actor identity for coaching workflows (Fas 04 / COACH-03).

The API authenticates with a single operator key, so per-user sessions do
not exist in this deployment shape. When ``SENTIMENT_OPERATOR_ID`` is
configured, the actor stamped on reviews/plans/assignments is always that
server-configured identity — a client-supplied ``reviewer_id``/``coach_id``
can never impersonate another operator. Without configuration the declared
value is kept but explicitly marked ``client_declared`` (legacy behavior,
never silently upgraded to ``server_configured``).
"""

from __future__ import annotations

from .settings import get_api_settings


def resolve_operator_actor(declared: str | None) -> tuple[str, str]:
    """Return ``(actor_id, actor_source)`` for a coaching mutation."""
    configured = (get_api_settings().operator_id or "").strip()
    if configured:
        return configured, "server_configured"
    return (declared or "").strip() or "coach", "client_declared"


__all__ = ["resolve_operator_actor"]
