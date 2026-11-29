"""Regression checks for the first security and recovery hardening increment."""
import json
import threading
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.jobs import IngestJobs, QueueFull


def test_production_fails_closed():
    with pytest.raises(ValueError, match="authentication"):
        create_app(production=True, enable_auth=False)
    with pytest.raises(ValueError, match="non-placeholder"):
        create_app(production=True, enable_auth=True, api_keys=["short"])


def test_scoped_keys_and_legacy_admin():
    app = create_app(rag_type="naive", vector_store_provider="faiss",
                     enable_auth=True, api_keys=["admin-test"], read_keys=["reader-test"],
                     write_keys=["writer-test"])
    rag = Mock()
    rag.add_texts.return_value = 1
    rag.num_documents = rag.num_chunks = 1
    rag.list_documents.return_value = []
    rag.delete_documents.return_value = 1
    app.state.rag = rag
    client = TestClient(app)
    data = {"texts": ["hello"]}
    assert client.post("/documents", json=data).status_code == 401
    assert client.post("/documents", json=data, headers={"X-API-Key": "reader-test"}).status_code == 403
    assert client.get("/documents", headers={"X-API-Key": "reader-test"}).status_code == 200
    assert client.post("/documents", json=data, headers={"X-API-Key": "writer-test"}).status_code == 200
    delete = {"filter": {"file_name": "x"}}
    assert client.request("DELETE", "/documents", json=delete,
                          headers={"X-API-Key": "writer-test"}).status_code == 403
    assert client.request("DELETE", "/documents", json=delete,
                          headers={"X-API-Key": "admin-test"}).status_code == 200


def test_ingest_file_count_limit():
    app = create_app(rag_type="naive", vector_store_provider="faiss", max_ingest_files=1)
    client = TestClient(app)
    assert client.post("/ingest", files=[("files", ("a.md", b"a")),
                                       ("files", ("b.md", b"b"))]).status_code == 413


def test_queue_bound_and_restart(tmp_path):
    path = tmp_path / "jobs.json"
    release = threading.Event()
    jobs = IngestJobs(max_pending=1, state_path=str(path))
    try:
        job, future = jobs.submit(lambda: int(release.wait(5)), ["a.md"])
        with pytest.raises(QueueFull):
            jobs.submit(lambda: 1, ["b.md"])
        release.set()
        future.result(timeout=5)
        assert jobs.get(job["job_id"])["status"] == "succeeded"
    finally:
        release.set()
        jobs.shutdown()
    data = json.loads(path.read_text())
    data[0]["status"] = "running"
    path.write_text(json.dumps(data))
    restored = IngestJobs(state_path=str(path))
    try:
        assert restored.get(job["job_id"])["status"] == "failed"
        assert "resubmit" in restored.get(job["job_id"])["error"]
    finally:
        restored.shutdown()


def test_failed_replacement_keeps_old_chunks(make_rag, monkeypatch, tmp_path):
    rag, _ = make_rag()
    path = tmp_path / "upload.md"
    path.write_text("Old version: the golden turtle.", encoding="utf-8")
    rag.add_files({"upload.md": path})
    before = [c.page_content for c in rag._chunks if c.metadata.get("file_name") == "upload.md"]
    path.write_text("New version: the silver dragon.", encoding="utf-8")

    def fail(*args, **kwargs):
        raise RuntimeError("embedding unavailable")

    monkeypatch.setattr(rag, "_add_chunks_to_vector_store", fail)
    with pytest.raises(RuntimeError, match="embedding unavailable"):
        rag.add_files({"upload.md": path})
    assert [c.page_content for c in rag._chunks if c.metadata.get("file_name") == "upload.md"] == before
    stored = rag.vector_store.get_all_documents()
    assert any("golden turtle" in c.page_content for c in stored)
    assert not any("silver dragon" in c.page_content for c in stored)
