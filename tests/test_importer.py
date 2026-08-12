from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest

from rag_benchmark.adapters.ragflow import RAGFlowClient
from rag_benchmark.ingestion.importer import CorpusImporter
from rag_benchmark.models import CorpusDocument
from rag_benchmark.retry import RetryPolicy

_FAKE_KEY = "s" + "k-" + "fake-secret-that-must-be-redacted"


def _document(index: int) -> CorpusDocument:
    identifier = f"doc-{index:020x}"
    return CorpusDocument(
        id=identifier,
        source_index=index,
        title=f"Title {index}",
        author="Author",
        source="news",
        published_at="2024-01-01",
        category="technology",
        url=f"https://example.test/{index}",
        body=f"Body for document {index}.",
        upload_filename=f"{identifier}.txt",
    )


class _RAGFlowRouter:
    def __init__(
        self,
        *,
        fail_filename: str | None = None,
        ambiguous_filename: str | None = None,
        ambiguous_parse: bool = False,
    ) -> None:
        self.documents: dict[str, dict[str, object]] = {}
        self.metadata: dict[str, dict[str, object]] = {}
        self.contents: dict[str, bytes] = {}
        self.fail_filename = fail_filename
        self.ambiguous_filename = ambiguous_filename
        self.ambiguous_parse = ambiguous_parse
        self.upload_calls = 0
        self.metadata_calls = 0
        self.parse_calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path.endswith("/datasets"):
            return self._json(
                request,
                {
                    "code": 0,
                    "data": [
                        {
                            "id": "dataset",
                            "name": "benchmark",
                            "embedding_model": "embed@Provider",
                            "description": (
                                "ragflow-multihop-benchmark "
                                "revision=71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82 "
                                "corpus_sha256="
                                "20b61b5ab84de84a927420c5d265b7ec8d859ae49980699958a787ade9e4d28f "
                                "upload_format=multihop-readable-text-v1"
                            ),
                            "chunk_method": "naive",
                            "parser_config": {
                                "chunk_token_num": 256,
                                "delimiter": "\n",
                            },
                        }
                    ],
                },
            )
        if request.method == "GET" and path.endswith("/datasets/dataset/documents"):
            requested_ids = set(request.url.params.get_list("ids"))
            documents = list(self.documents.values())
            if requested_ids:
                documents = [item for item in documents if str(item["id"]) in requested_ids]
            return self._json(
                request,
                {"code": 0, "data": {"total": len(documents), "docs": documents}},
            )
        if request.method == "POST" and path.endswith("/datasets/dataset/documents"):
            self.upload_calls += 1
            matched = re.search(rb'filename="([^"]+)"', request.content)
            assert matched is not None
            filename = matched.group(1).decode("utf-8")
            if filename == self.fail_filename:
                return self._json(
                    request,
                    {
                        "code": 101,
                        "message": f"rejected {_FAKE_KEY}",
                    },
                )
            identifier = f"rf-{Path(filename).stem}"
            uploaded_content = request.content.split(b"\r\n\r\n", 1)[1].rsplit(
                b"\r\n--", 1
            )[0]
            document: dict[str, object] = {
                "id": identifier,
                "name": filename,
                "location": filename,
                "run": "UNSTART",
                "progress": 0.0,
                "chunk_count": 0,
                "token_count": 0,
                "size": len(uploaded_content),
                "chunk_method": "naive",
                "parser_config": {"chunk_token_num": 256, "delimiter": "\n"},
                "meta_fields": {},
            }
            self.documents[filename] = document
            self.contents[filename] = uploaded_content
            if filename == self.ambiguous_filename:
                self.ambiguous_filename = None
                raise httpx.ReadTimeout("response lost", request=request)
            return self._json(request, {"code": 0, "data": [document]})
        if request.method == "PATCH" and "/documents/" in path:
            self.metadata_calls += 1
            identifier = path.rsplit("/", 1)[-1]
            payload = json.loads(request.content)
            self.metadata[identifier] = payload["meta_fields"]
            for document in self.documents.values():
                if document["id"] == identifier:
                    document["meta_fields"] = payload["meta_fields"]
            return self._json(request, {"code": 0, "data": payload})
        if request.method == "POST" and path.endswith("/datasets/dataset/chunks"):
            self.parse_calls += 1
            payload = json.loads(request.content)
            ids = set(payload["document_ids"])
            for document in self.documents.values():
                if document["id"] in ids:
                    document.update(
                        {"run": "DONE", "progress": 1.0, "chunk_count": 1, "token_count": 8}
                    )
            if self.ambiguous_parse:
                self.ambiguous_parse = False
                raise httpx.ReadTimeout("parse response lost", request=request)
            return self._json(request, {"code": 0})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    @staticmethod
    def _json(request: httpx.Request, value: object) -> httpx.Response:
        return httpx.Response(200, json=value, request=request)


def _client(router: _RAGFlowRouter, monkeypatch: object) -> RAGFlowClient:
    # The object is a pytest MonkeyPatch without importing pytest just for a type.
    monkeypatch.setenv("RAGFLOW_API_KEY", "ragflow-test-token")  # type: ignore[attr-defined]
    raw = httpx.Client(
        base_url="https://ragflow.test/api/v1/",
        transport=httpx.MockTransport(router),
    )
    return RAGFlowClient(
        base_url="https://ragflow.test",
        http_client=raw,
        retry_policy=RetryPolicy(max_retries=0),
        sleep=lambda _: None,
    )


def test_import_is_idempotent_and_resume_state_is_persisted(tmp_path: Path, monkeypatch: object) -> None:
    router = _RAGFlowRouter()
    state_path = tmp_path / "state/import.json"
    failures_path = tmp_path / "reports/failures.json"
    importer = CorpusImporter(
        _client(router, monkeypatch),
        dataset_name="benchmark",
        embedding_model="embed@Provider",
        state_path=state_path,
        failure_report_path=failures_path,
        polling_interval_seconds=0.01,
    )
    documents = [_document(1), _document(2)]

    first = importer.run(documents)
    assert first.uploaded_documents == 2
    assert first.parsed_documents == 2
    assert first.done_documents == 2
    assert first.failed_documents == 0
    assert state_path.exists()
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert set(state["documents"]) == {item.id for item in documents}
    assert all(item["status"] == "DONE" for item in state["documents"].values())
    assert state["corpus_revision"] == "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
    assert state["parser_config"]["chunk_token_num"] == 256
    assert state["corpus_files"]["corpus.json"]["sha256"]
    assert router.metadata[f"rf-{documents[0].id}"]["canonical_document_id"] == documents[0].id
    assert router.contents[documents[0].upload_filename].startswith(b"Title: Title 1\n")
    assert b"Body for document 1." in router.contents[documents[0].upload_filename]

    second = importer.run(documents)
    assert second.uploaded_documents == 0
    assert second.reused_documents == 2
    assert second.parsed_documents == 0
    assert second.done_documents == 2
    assert router.upload_calls == 2
    assert router.metadata_calls == 2
    assert router.parse_calls == 1
    failure_report = json.loads(failures_path.read_text(encoding="utf-8"))
    assert failure_report["failure_count"] == 0


def test_failed_document_is_reported_without_secret_or_fake_success(
    tmp_path: Path, monkeypatch: object
) -> None:
    documents = [_document(1), _document(2)]
    router = _RAGFlowRouter(fail_filename=documents[1].upload_filename)
    failures_path = tmp_path / "failures.json"
    importer = CorpusImporter(
        _client(router, monkeypatch),
        dataset_name="benchmark",
        embedding_model="embed@Provider",
        state_path=tmp_path / "state.json",
        failure_report_path=failures_path,
        polling_interval_seconds=0.01,
    )

    result = importer.run(documents)
    assert result.done_documents == 1
    assert result.failed_documents == 1
    report_text = failures_path.read_text(encoding="utf-8")
    assert _FAKE_KEY not in report_text
    report = json.loads(report_text)
    assert report["failure_count"] == 1
    assert report["failures"][0]["document_id"] == documents[1].id
    assert report["failures"][0]["stage"] == "upload"


def test_ambiguous_upload_is_reconciled_without_duplicate_post(
    tmp_path: Path, monkeypatch: object
) -> None:
    document = _document(1)
    router = _RAGFlowRouter(ambiguous_filename=document.upload_filename)
    importer = CorpusImporter(
        _client(router, monkeypatch),
        dataset_name="benchmark",
        embedding_model="embed@Provider",
        state_path=tmp_path / "state.json",
        failure_report_path=tmp_path / "failures.json",
        polling_interval_seconds=0.01,
    )

    result = importer.run([document])
    assert result.done_documents == 1
    assert result.uploaded_documents == 1
    assert router.upload_calls == 1
    assert set(router.documents) == {document.upload_filename}


def test_existing_document_requires_remote_metadata_provenance(
    tmp_path: Path, monkeypatch: object
) -> None:
    document = _document(1)
    router = _RAGFlowRouter()
    importer = CorpusImporter(
        _client(router, monkeypatch),
        dataset_name="benchmark",
        embedding_model="embed@Provider",
        state_path=tmp_path / "state.json",
        failure_report_path=tmp_path / "failures.json",
        polling_interval_seconds=0.01,
    )
    assert importer.run([document]).done_documents == 1
    router.documents[document.upload_filename]["meta_fields"] = {
        **router.metadata[f"rf-{document.id}"],
        "content_sha256": "0" * 64,
    }

    result = importer.run([document])
    assert result.failed_documents == 1
    assert router.metadata_calls == 1
    report = json.loads((tmp_path / "failures.json").read_text(encoding="utf-8"))
    assert "provenance mismatch" in report["failures"][0]["message"]


def test_ambiguous_parse_submission_is_reconciled_without_replay(
    tmp_path: Path, monkeypatch: object
) -> None:
    document = _document(1)
    router = _RAGFlowRouter(ambiguous_parse=True)
    importer = CorpusImporter(
        _client(router, monkeypatch),
        dataset_name="benchmark",
        embedding_model="embed@Provider",
        state_path=tmp_path / "state.json",
        failure_report_path=tmp_path / "failures.json",
        polling_interval_seconds=0.01,
    )

    result = importer.run([document])
    assert result.done_documents == 1
    assert result.parsed_documents == 1
    assert router.parse_calls == 1


def test_unexpected_remote_document_fails_before_mutation(
    tmp_path: Path, monkeypatch: object
) -> None:
    document = _document(1)
    router = _RAGFlowRouter()
    router.documents["pollution-1.txt"] = {
        "id": "unexpected",
        "name": "pollution-1.txt",
        "size": 1,
        "run": "DONE",
        "chunk_method": "naive",
        "parser_config": {"chunk_token_num": 256, "delimiter": "\n"},
        "meta_fields": {},
    }
    importer = CorpusImporter(
        _client(router, monkeypatch),
        dataset_name="benchmark",
        embedding_model="embed@Provider",
        state_path=tmp_path / "state.json",
        failure_report_path=tmp_path / "failures.json",
    )

    with pytest.raises(RuntimeError, match="unexpected documents"):
        importer.run([document])
    assert router.upload_calls == 0
    assert router.metadata_calls == 0
