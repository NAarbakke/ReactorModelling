"""Background jobs (sweeps): one worker thread, progress, cancellation.

A job is a function ``work(progress) -> result``. It calls ``progress(done, total)`` as it goes;
a cancelled job raises :class:`JobCancelledError` from its next ``progress`` call, so
cancellation takes effect between grid points. Jobs run one at a time: the solver is CPU-bound,
and a second job in parallel would only slow both down.
"""

from __future__ import annotations

import threading
import traceback
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = ["Job", "JobCancelledError", "JobManager"]

State = Literal["queued", "running", "done", "failed", "cancelled"]
Progress = Callable[[int, int], None]


class JobCancelledError(Exception):
    """Raised inside a job's progress callback once the job is cancelled."""


@dataclass
class Job:
    id: str
    kind: str
    state: State = "queued"
    progress: tuple[int, int] = (0, 0)
    result: Any = None
    error: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def status(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "state": self.state,
            "progress": list(self.progress),
            "error": self.error,
        }


class JobManager:
    """Runs jobs on one worker thread and keeps the most recent ones."""

    MAX_KEPT = 50

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reactorcore-job")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(self, kind: str, work: Callable[[Progress], Any]) -> str:
        job = Job(uuid.uuid4().hex[:12], kind)
        with self._lock:
            self._jobs[job.id] = job
            while len(self._jobs) > self.MAX_KEPT:
                oldest = next(iter(self._jobs))
                if self._jobs[oldest].state in ("queued", "running"):
                    break
                del self._jobs[oldest]
        self._executor.submit(self._run, job, work)
        return job.id

    def _run(self, job: Job, work: Callable[[Progress], Any]) -> None:
        def progress(done: int, total: int) -> None:
            if job.cancel_event.is_set():
                raise JobCancelledError
            job.progress = (done, total)

        if job.cancel_event.is_set():
            job.state = "cancelled"
            return
        job.state = "running"
        try:
            job.result = work(progress)
            job.state = "done"
        except JobCancelledError:
            job.state = "cancelled"
        except Exception as exc:  # reported to the client, never raised into the server
            job.error = f"{type(exc).__name__}: {exc}"
            job.state = "failed"
            traceback.print_exc()

    def _get(self, job_id: str) -> Job:
        with self._lock:
            return self._jobs[job_id]  # KeyError: unknown job

    def status(self, job_id: str) -> dict[str, Any]:
        return self._get(job_id).status()

    def result(self, job_id: str) -> Any:
        return self._get(job_id).result

    def cancel(self, job_id: str) -> None:
        self._get(job_id).cancel_event.set()

    def shutdown(self) -> None:
        for job in self._jobs.values():
            job.cancel_event.set()
        self._executor.shutdown(wait=False, cancel_futures=True)
