"""
Background ingestion jobs
=========================

``POST /ingest`` answers with a job id at once; the files are loaded (OCR
included), embedded and indexed afterwards. Jobs run one at a time on a single
worker thread, so index writes never overlap; queries keep running meanwhile
(the RAG pipeline's index lock lets searches and a write take turns).

Durable job records and optional recovery callbacks support replay after restart.
The queue is bounded and runs in one process; callbacks themselves are never serialized.
"""

import logging
import json
import os
import tempfile
from pathlib import Path
import threading
import uuid
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

FINISHED = ("succeeded", "failed")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class QueueFull(RuntimeError):
    """No more queued or running jobs are accepted."""


class IngestJobs:
    """Queue of indexing jobs run one by one in a background thread."""

    def __init__(self, max_jobs: int = 100, max_pending: int = 16,
                 state_path: Optional[str] = None, expose_errors: bool = True,
                 recover: Optional[Callable] = None):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")
        self._jobs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._lock = threading.Lock()
        self.max_jobs = max(1, max_jobs)
        self.max_pending = max(1, max_pending)
        self.state_path = Path(state_path) if state_path else None
        self.expose_errors = expose_errors
        replay = []
        if self.state_path and self.state_path.exists():
            for job in json.loads(self.state_path.read_text(encoding="utf-8")):
                if job["status"] not in FINISHED or (
                    job.get("recovering") and job["status"] == "failed"
                ):
                    if recover and job.get("payload_dir"):
                        try:
                            work, cleanup = recover(job)
                            job.update(status="queued", recovering=True, error=None,
                                       started_at=None, finished_at=None)
                            replay.append((job["job_id"], work, cleanup))
                        except Exception:
                            logger.exception("Cannot recover ingestion job")
                            job.update(status="failed", recovering=True,
                                       error="Recovery payload unavailable", finished_at=_now())
                    else:
                        job.update(status="failed", error="Interrupted by restart; resubmit upload",
                                   finished_at=_now(), recovering=bool(recover))
                elif job.get("payload_dir") and recover:
                    # A crash after completion was recorded but before cleanup
                    # must never execute the completed job a second time.
                    try:
                        _, cleanup = recover(job)
                        if cleanup:
                            cleanup()
                    except Exception:
                        logger.debug("Completed job payload already absent or inaccessible")
                    if not job.get("finished_at"):
                        job["finished_at"] = _now()
                self._jobs[job["job_id"]] = job
        self._forget_old_jobs()
        self._persist()
        for job_id, work, cleanup in replay:
            self._executor.submit(self._run, job_id, work, cleanup)

    @property
    def recovery_blocked(self) -> bool:
        with self._lock:
            return any(j.get("recovering") and j["status"] != "succeeded"
                       for j in self._jobs.values())

    def _persist(self):
        """Atomic replacement on the same filesystem; caller holds the lock."""
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=self.state_path.parent, prefix=".jobs-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(list(self._jobs.values()), handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(name, self.state_path)
        finally:
            if os.path.exists(name):
                os.unlink(name)

    def submit(
        self,
        work: Callable[[], int],
        files: List[str],
        cleanup: Optional[Callable[[], None]] = None,
        payload_dir: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Future]:
        """
        Queue ``work`` (returns the number of chunks indexed).

        ``cleanup`` runs after the job whatever happens, e.g. to delete the
        uploaded files. Returns the job record and a future for callers that
        want to wait.
        """
        job_id = uuid.uuid4().hex
        job = {
            "job_id": job_id,
            "status": "queued",
            "files": list(files),
            "chunks": None,
            "error": None,
            "created_at": _now(),
            "started_at": None,
            "finished_at": None,
            "payload_dir": payload_dir,
            "recovering": False,
        }
        with self._lock:
            pending = sum(j["status"] not in FINISHED or not j.get("finished_at")
                          for j in self._jobs.values())
            if pending >= self.max_pending:
                raise QueueFull("Ingestion queue full")
            self._jobs[job_id] = job
            try:
                self._forget_old_jobs()
                self._persist()
                future = self._executor.submit(self._run, job_id, work, cleanup)
            except Exception:
                self._jobs.pop(job_id, None)
                self._persist()
                raise
            snapshot = dict(job)
        return snapshot, future

    def _run(self, job_id: str, work: Callable[[], int], cleanup: Optional[Callable[[], None]]) -> None:
        # Persist the running state before work; on state-storage failure keep
        # the payload intact so startup can recover the last durable record.
        self._update(job_id, status="running", started_at=_now())
        try:
            chunks = work()
            self._update(job_id, status="succeeded", chunks=chunks)
        except Exception as e:
            if self.expose_errors:
                logger.exception(f"Ingest job {job_id} failed")
            else:
                logger.error("Ingest job %s failed (%s)", job_id, type(e).__name__)
            detail = f"{type(e).__name__}: {e}" if self.expose_errors else "Ingestion failed"
            self._update(job_id, status="failed", error=detail)
            # Failed recovery must retain the payload for an operator retry.
            if (self.get(job_id) or {}).get("recovering"):
                self._update(job_id, finished_at=_now())
                return self.get(job_id)
        if cleanup:
            try:
                cleanup()
            except Exception as e:
                logger.warning(f"Ingest job {job_id} cleanup failed: {e}")
        self._update(job_id, finished_at=_now())
        return self.get(job_id)

    def _update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(fields)
                self._persist()

    def _forget_old_jobs(self) -> None:
        """Drop the oldest finished records beyond max_jobs (caller holds the lock)."""
        excess = len(self._jobs) - self.max_jobs
        for job_id in [jid for jid, job in self._jobs.items()
                       if job["status"] in FINISHED and job.get("finished_at")
                       and not (job.get("recovering") and job["status"] == "failed")][:max(0, excess)]:
            del self._jobs[job_id]

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def list(self) -> List[Dict[str, Any]]:
        """Most recent first."""
        with self._lock:
            return [dict(job) for job in reversed(self._jobs.values())]

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)
