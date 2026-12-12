"""Shared in-process job slot across legacy and versioned Phase 5 routes."""
from __future__ import annotations

import threading
from typing import Dict, Optional


class GlobalJobCoordinator:
    """Atomically enforce one active simulation across all Phase 5 API surfaces."""

    def __init__(self):
        self._lock = threading.Lock()
        self._active: Optional[Dict[str, str]] = None

    def acquire(self, job_id: str, surface: str) -> bool:
        with self._lock:
            if self._active is not None:
                return False
            self._active = {"job_id": job_id, "surface": surface}
            return True

    def release(self, job_id: str) -> bool:
        with self._lock:
            if self._active is None or self._active["job_id"] != job_id:
                return False
            self._active = None
            return True

    def snapshot(self) -> Optional[Dict[str, str]]:
        with self._lock:
            return dict(self._active) if self._active is not None else None

    def reset_for_tests(self) -> None:
        """Clear process state between isolated unit tests."""
        with self._lock:
            self._active = None


GLOBAL_JOB_COORDINATOR = GlobalJobCoordinator()
