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



def test_untrusted_faiss_index_fails_closed(tmp_path, monkeypatch):
    from langchain_core.documents import Document
    from src.core.vector_store import VectorStoreManager
    from tests.fakes import fake_embeddings_manager

    store = VectorStoreManager("faiss", fake_embeddings_manager(), persist_directory=str(tmp_path))
    store.add_documents([Document(page_content="trusted fixture")], ids=["fixture"])
    store.persist()
    store.close()
    monkeypatch.delenv("RAG_TRUST_FAISS_INDEX", raising=False)
    reopened = VectorStoreManager("faiss", fake_embeddings_manager(), persist_directory=str(tmp_path))
    with pytest.raises(ValueError, match="RAG_TRUST_FAISS_INDEX"):
        reopened.get_all_documents()


def test_auth_storage_hashes_and_migrates_legacy_keys(tmp_path):
    from src.auth.auth_manager import AuthManager

    path = tmp_path / "auth.json"
    auth = AuthManager(str(path))
    auth.create_user("reader")
    secret = auth.create_api_key("reader", permissions=["read"])
    assert secret not in path.read_text()
    assert AuthManager(str(path)).check_permission(secret, "read")

    data = json.loads(path.read_text())
    record = next(iter(data["api_keys"].values()))
    record["key"] = secret
    data["api_keys"] = {secret: record}
    data.pop("version")
    path.write_text(json.dumps(data))
    migrated = AuthManager(str(path))
    assert migrated.verify_api_key(secret).id == "reader"
    assert secret not in path.read_text()
    migrated.revoke_api_key(secret)
    assert not AuthManager(str(path)).check_permission(secret, "read")


def test_chunked_request_body_limit():
    import asyncio
    import httpx
    from fastapi import FastAPI, Request
    from src.api.body_limit import BodyLimitMiddleware

    app = FastAPI()
    app.add_middleware(BodyLimitMiddleware, max_bytes=8)

    @app.post("/")
    async def endpoint(request: Request):
        return {"size": len(await request.body())}

    async def chunks():
        yield b"12345"
        yield b"67890"

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://test") as client:
            assert (await client.post("/", content=chunks())).status_code == 413
            assert (await client.post("/", content=b"123")).json() == {"size": 3}

    asyncio.run(run())



def test_durable_recovery_replays_interrupted_job(tmp_path):
    path = tmp_path / "jobs.json"
    payload = tmp_path / "payload.md"
    payload.write_text("document")
    job = {"job_id": "interrupted", "status": "running", "files": ["payload.md"],
           "created_at": "2026-01-01", "started_at": "2026-01-01", "finished_at": None,
           "chunks": None, "error": None, "payload_dir": "rag-ingest-example"}
    path.write_text(json.dumps([job]))
    started, release = threading.Event(), threading.Event()

    def recover(record):
        assert record["payload_dir"] == "rag-ingest-example"

        def work():
            started.set()
            assert release.wait(5)
            assert payload.read_text() == "document"
            return 2

        return work, payload.unlink

    jobs = IngestJobs(state_path=str(path), recover=recover)
    try:
        assert started.wait(5)
        assert jobs.recovery_blocked
        release.set()
    finally:
        release.set()
        jobs.shutdown()
    assert jobs.get("interrupted")["status"] == "succeeded"
    assert not jobs.recovery_blocked and not payload.exists()
    restored = IngestJobs(state_path=str(path), recover=lambda _: (lambda: pytest.fail("replayed completed work"), None))
    try:
        assert restored.get("interrupted")["status"] == "succeeded"
    finally:
        restored.shutdown()


def test_missing_recovery_payload_blocks_readiness(tmp_path):
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps([{"job_id": "broken", "status": "running",
                                "payload_dir": "rag-ingest-missing", "files": ["a.md"]}]))

    def missing(_):
        raise FileNotFoundError

    jobs = IngestJobs(state_path=str(path), recover=missing)
    try:
        assert jobs.recovery_blocked
        assert jobs.get("broken")["status"] == "failed"
    finally:
        jobs.shutdown()
