from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_benchmark.adapters.multihop import MultiHopAdapter, MultiHopSchemaError

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def adapter() -> MultiHopAdapter:
    return MultiHopAdapter(
        FIXTURES / "multihop_sample.json",
        FIXTURES / "corpus_sample.json",
    )


def _copy_json_with_mutation(source: Path, destination: Path, mutation: object) -> Path:
    value = json.loads(source.read_text(encoding="utf-8"))
    assert isinstance(value, list)
    mutation(value)  # type: ignore[operator]
    destination.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return destination


def test_loads_strict_schema_and_maps_evidence_to_stable_documents(
    adapter: MultiHopAdapter,
) -> None:
    corpus = adapter.load_corpus()
    samples = adapter.load_samples()

    assert len(corpus) == 4
    assert len(samples) == 4
    assert len({document.id for document in corpus}) == 4
    assert len({sample.id for sample in samples}) == 4
    assert all(document.id.startswith("doc-") for document in corpus)
    assert all(document.upload_filename == f"{document.id}.txt" for document in corpus)
    assert all(sample.id.startswith("query-") for sample in samples)

    documents_by_url = {document.url: document for document in corpus}
    first = samples[0]
    assert first.source_index == 0
    assert first.metadata == {"question_type": "inference_query", "evidence_count": 2}
    assert first.gold_evidence[0].document_id == documents_by_url["https://news.example/alpha"].id
    assert first.gold_evidence[1].author is None
    assert samples[2].gold_evidence[1].author == ""
    assert samples[-1].metadata["question_type"] == "null_query"
    assert samples[-1].gold_evidence == ()


def test_ids_do_not_depend_on_source_array_order(adapter: MultiHopAdapter, tmp_path: Path) -> None:
    original_documents = {document.url: document.id for document in adapter.load_corpus()}
    original_samples = {sample.query: sample.id for sample in adapter.load_samples()}

    corpus_path = _copy_json_with_mutation(
        FIXTURES / "corpus_sample.json",
        tmp_path / "corpus.json",
        lambda value: value.reverse(),
    )
    questions_path = _copy_json_with_mutation(
        FIXTURES / "multihop_sample.json",
        tmp_path / "questions.json",
        lambda value: value.reverse(),
    )
    reordered = MultiHopAdapter(questions_path, corpus_path)

    assert {document.url: document.id for document in reordered.load_corpus()} == original_documents
    assert {sample.query: sample.id for sample in reordered.load_samples()} == original_samples


def test_schema_rejects_extra_fields(tmp_path: Path) -> None:
    def add_field(value: list[object]) -> None:
        assert isinstance(value[0], dict)
        value[0]["invented"] = True

    questions_path = _copy_json_with_mutation(
        FIXTURES / "multihop_sample.json",
        tmp_path / "questions.json",
        add_field,
    )
    adapter = MultiHopAdapter(questions_path, FIXTURES / "corpus_sample.json")

    with pytest.raises(MultiHopSchemaError, match=r"schema mismatch.*extra=\['invented'\]"):
        adapter.load_samples()


@pytest.mark.parametrize("field", ["title", "source", "published_at"])
def test_evidence_metadata_mismatch_is_reported_and_refused(tmp_path: Path, field: str) -> None:
    def change_evidence(value: list[object]) -> None:
        question = value[0]
        assert isinstance(question, dict)
        evidence = question["evidence_list"][0]
        evidence[field] = "2024-01-01T00:00:00+00:00" if field == "published_at" else "wrong"

    questions_path = _copy_json_with_mutation(
        FIXTURES / "multihop_sample.json",
        tmp_path / "questions.json",
        change_evidence,
    )
    adapter = MultiHopAdapter(questions_path, FIXTURES / "corpus_sample.json")

    summary = adapter.validate()
    assert summary["valid"] is False
    assert summary["evidence"]["metadata_mismatch_count"] == 1
    with pytest.raises(MultiHopSchemaError, match=rf"\.{field}: does not match"):
        adapter.load_samples()


def test_fact_must_map_to_body_using_official_normalization(tmp_path: Path) -> None:
    def change_fact(value: list[object]) -> None:
        question = value[0]
        assert isinstance(question, dict)
        question["evidence_list"][0]["fact"] = "This sentence never occurs."

    questions_path = _copy_json_with_mutation(
        FIXTURES / "multihop_sample.json",
        tmp_path / "questions.json",
        change_fact,
    )
    adapter = MultiHopAdapter(questions_path, FIXTURES / "corpus_sample.json")

    assert adapter.validate()["evidence"]["fact_mismatch_count"] == 1
    with pytest.raises(MultiHopSchemaError, match="fact is not contained"):
        adapter.load_samples()


def test_validation_summary_and_markdown(adapter: MultiHopAdapter, tmp_path: Path) -> None:
    summary = adapter.validate()

    assert summary["valid"] is True
    assert summary["official_complete"] is False
    assert summary["queries"]["count"] == 4
    assert summary["queries"]["question_types"] == {
        "comparison_query": 1,
        "inference_query": 1,
        "null_query": 1,
        "temporal_query": 1,
    }
    assert summary["documents"]["count"] == 4
    assert summary["documents"]["referenced_count"] == 4
    assert summary["documents"]["orphan_count"] == 0
    assert summary["evidence"]["count"] == 6
    assert summary["evidence"]["missing_document_count"] == 0
    assert summary["evidence"]["fact_mismatch_count"] == 0
    assert summary["evidence"]["repeated_document_reference_count"] == 0
    assert summary["evidence"]["exact_duplicate_within_query_count"] == 0

    report_path = adapter.write_validation_report(tmp_path / "dataset_validation.md")
    report = report_path.read_text(encoding="utf-8")
    assert "**Integrity status:** PASS" in report
    assert "| Queries | 4 | 2556 |" in report
    assert "`null_query` records intentionally have no gold evidence" in report


def test_deterministic_stratified_selection_is_nested_and_resumable(
    adapter: MultiHopAdapter,
) -> None:
    first_two = adapter.select_samples(2, seed=42)
    first_three = adapter.select_samples(3, seed=42)
    resumed = adapter.select_samples(2, seed=42, start_index=1)

    assert [sample.id for sample in first_two] == [sample.id for sample in first_three[:2]]
    assert [sample.id for sample in resumed] == [sample.id for sample in first_three[1:3]]
    assert [sample.id for sample in adapter.select_samples(None, seed=42)] == [
        sample.id for sample in adapter.select_samples(4, seed=42)
    ]
    assert adapter.select_samples(0, seed=42) == []
    with pytest.raises(ValueError, match="limit"):
        adapter.select_samples(-1)
    with pytest.raises(ValueError, match="start_index"):
        adapter.select_samples(1, start_index=-1)


def test_export_corpus_uses_recoverable_ids_and_deterministic_manifest(
    adapter: MultiHopAdapter, tmp_path: Path
) -> None:
    manifest = adapter.export_corpus(tmp_path / "upload")

    assert manifest["document_count"] == 4
    assert manifest["filename_contract"] == "<canonical_document_id>.txt"
    for entry in manifest["documents"]:
        path = tmp_path / "upload" / entry["filename"]
        assert path.stem == entry["id"]
        assert path.is_file()
        assert "URL: https://" in path.read_text(encoding="utf-8")

    first_manifest = (tmp_path / "upload" / "manifest.json").read_bytes()
    second = adapter.export_corpus(tmp_path / "upload")
    assert second == manifest
    assert (tmp_path / "upload" / "manifest.json").read_bytes() == first_manifest
