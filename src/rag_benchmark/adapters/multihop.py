from __future__ import annotations

import hashlib
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from rag_benchmark.io import atomic_write_json, atomic_write_text, read_json
from rag_benchmark.models import BenchmarkSample, CorpusDocument, GoldEvidence

QUESTION_KEYS = frozenset({"query", "answer", "question_type", "evidence_list"})
EVIDENCE_KEYS = frozenset({"title", "author", "url", "source", "category", "published_at", "fact"})
CORPUS_KEYS = frozenset({"title", "author", "source", "published_at", "category", "url", "body"})
QUESTION_TYPES = frozenset({"comparison_query", "inference_query", "null_query", "temporal_query"})
OFFICIAL_QUERY_COUNT = 2_556
OFFICIAL_DOCUMENT_COUNT = 609
DEFAULT_SELECTION_SEED = 20_260_812


class MultiHopSchemaError(ValueError):
    """Raised when a pinned MultiHop-RAG artifact does not match its public schema."""


def _require_exact_keys(value: Any, expected: frozenset[str], location: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise MultiHopSchemaError(f"{location}: expected an object, got {type(value).__name__}")
    keys = set(value)
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        raise MultiHopSchemaError(f"{location}: schema mismatch; missing={missing}, extra={extra}")
    return value


def _require_string(value: Any, location: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str:
        raise MultiHopSchemaError(f"{location}: expected a string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise MultiHopSchemaError(f"{location}: must not be empty")
    return value


def _require_author(value: Any, location: str) -> str | None:
    if value is None:
        return None
    # The pinned artifacts use both null and an empty string for an unknown
    # byline. Empty is therefore valid for this nullable field only.
    return _require_string(value, location, allow_empty=True)


def _require_url(value: Any, location: str) -> str:
    url = _require_string(value, location)
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise MultiHopSchemaError(f"{location}: expected an absolute HTTP(S) URL")
    return url


def _require_timestamp(value: Any, location: str) -> str:
    timestamp = _require_string(value, location)
    try:
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise MultiHopSchemaError(f"{location}: invalid ISO-8601 timestamp {timestamp!r}") from exc
    return timestamp


def _canonical_url(value: str) -> str:
    parsed = urlsplit(value.strip())
    hostname = (parsed.hostname or "").lower()
    port = parsed.port
    if port is not None and not (
        (parsed.scheme.lower() == "http" and port == 80) or (parsed.scheme.lower() == "https" and port == 443)
    ):
        hostname = f"{hostname}:{port}"
    if parsed.username is not None:
        credentials = parsed.username
        if parsed.password is not None:
            credentials += f":{parsed.password}"
        hostname = f"{credentials}@{hostname}"
    return urlunsplit((parsed.scheme.lower(), hostname, parsed.path, parsed.query, ""))


def _stable_id(prefix: str, value: str) -> str:
    normalized = unicodedata.normalize("NFC", value.strip())
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:20]
    return f"{prefix}-{digest}"


def _official_normalize(value: str) -> str:
    """Match the normalization in upstream retrieval_evaluate.py exactly."""

    return value.replace(" ", "").replace("\n", "")


def _parse_evidence(value: Any, location: str) -> dict[str, Any]:
    item = _require_exact_keys(value, EVIDENCE_KEYS, location)
    return {
        "title": _require_string(item["title"], f"{location}.title"),
        "author": _require_author(item["author"], f"{location}.author"),
        "url": _require_url(item["url"], f"{location}.url"),
        "source": _require_string(item["source"], f"{location}.source"),
        "category": _require_string(item["category"], f"{location}.category"),
        "published_at": _require_timestamp(item["published_at"], f"{location}.published_at"),
        "fact": _require_string(item["fact"], f"{location}.fact"),
    }


def _parse_question(value: Any, index: int) -> dict[str, Any]:
    location = f"questions[{index}]"
    item = _require_exact_keys(value, QUESTION_KEYS, location)
    question_type = _require_string(item["question_type"], f"{location}.question_type")
    if question_type not in QUESTION_TYPES:
        raise MultiHopSchemaError(
            f"{location}.question_type: expected one of {sorted(QUESTION_TYPES)}, got {question_type!r}"
        )
    evidence_raw = item["evidence_list"]
    if type(evidence_raw) is not list:
        raise MultiHopSchemaError(f"{location}.evidence_list: expected a list")
    evidence = [
        _parse_evidence(entry, f"{location}.evidence_list[{evidence_index}]")
        for evidence_index, entry in enumerate(evidence_raw)
    ]
    return {
        "query": _require_string(item["query"], f"{location}.query"),
        "answer": _require_string(item["answer"], f"{location}.answer"),
        "question_type": question_type,
        "evidence_list": evidence,
    }


def _parse_document(value: Any, index: int) -> dict[str, Any]:
    location = f"corpus[{index}]"
    item = _require_exact_keys(value, CORPUS_KEYS, location)
    return {
        "title": _require_string(item["title"], f"{location}.title"),
        "author": _require_author(item["author"], f"{location}.author"),
        "source": _require_string(item["source"], f"{location}.source"),
        "published_at": _require_timestamp(item["published_at"], f"{location}.published_at"),
        "category": _require_string(item["category"], f"{location}.category"),
        "url": _require_url(item["url"], f"{location}.url"),
        "body": _require_string(item["body"], f"{location}.body"),
    }


def _load_array(path: Path, label: str) -> list[Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Pinned MultiHop-RAG {label} file does not exist: {path}")
    value = read_json(path)
    if type(value) is not list:
        raise MultiHopSchemaError(f"{path}: expected a top-level JSON array")
    return value


def _render_document(document: CorpusDocument) -> str:
    author = document.author if document.author is not None else ""
    return (
        f"Title: {document.title}\n"
        f"Author: {author}\n"
        f"Source: {document.source}\n"
        f"Published at: {document.published_at}\n"
        f"Category: {document.category}\n"
        f"URL: {document.url}\n\n"
        f"{document.body}\n"
    )


class MultiHopAdapter:
    """Strict, read-only adapter for the two pinned official MultiHop-RAG JSON files."""

    def __init__(self, qa_path: str | Path, corpus_path: str | Path) -> None:
        self.qa_path = Path(qa_path).expanduser().resolve()
        self.corpus_path = Path(corpus_path).expanduser().resolve()
        self._questions: list[dict[str, Any]] | None = None
        self._documents: list[dict[str, Any]] | None = None

    def _load_questions(self) -> list[dict[str, Any]]:
        if self._questions is None:
            raw = _load_array(self.qa_path, "question")
            self._questions = [_parse_question(value, index) for index, value in enumerate(raw)]
        return self._questions

    def _load_documents(self) -> list[dict[str, Any]]:
        if self._documents is None:
            raw = _load_array(self.corpus_path, "corpus")
            self._documents = [_parse_document(value, index) for index, value in enumerate(raw)]
        return self._documents

    def load_corpus(self) -> list[CorpusDocument]:
        documents: list[CorpusDocument] = []
        seen_ids: dict[str, str] = {}
        for index, item in enumerate(self._load_documents()):
            canonical_url = _canonical_url(item["url"])
            document_id = _stable_id("doc", canonical_url)
            if document_id in seen_ids:
                raise MultiHopSchemaError(
                    "corpus contains duplicate/colliding canonical URLs: "
                    f"{seen_ids[document_id]!r} and {item['url']!r}"
                )
            seen_ids[document_id] = item["url"]
            documents.append(
                CorpusDocument(
                    id=document_id,
                    source_index=index,
                    title=item["title"],
                    author=item["author"],
                    source=item["source"],
                    published_at=item["published_at"],
                    category=item["category"],
                    url=item["url"],
                    body=item["body"],
                    upload_filename=f"{document_id}.txt",
                )
            )
        return documents

    def load_samples(self) -> list[BenchmarkSample]:
        corpus = self.load_corpus()
        documents_by_url = {_canonical_url(document.url): document for document in corpus}
        samples: list[BenchmarkSample] = []
        seen_sample_ids: dict[str, str] = {}

        for index, item in enumerate(self._load_questions()):
            evidence_list = item["evidence_list"]
            if item["question_type"] == "null_query" and evidence_list:
                raise MultiHopSchemaError(f"questions[{index}]: null_query must have no evidence")
            if item["question_type"] != "null_query" and not evidence_list:
                raise MultiHopSchemaError(f"questions[{index}]: non-null query must have evidence")

            sample_id = _stable_id("query", item["query"])
            if sample_id in seen_sample_ids:
                first_index = seen_sample_ids[sample_id]
                raise MultiHopSchemaError(
                    f"questions contain duplicate/colliding queries at {first_index} and {index}"
                )
            seen_sample_ids[sample_id] = str(index)

            gold_evidence: list[GoldEvidence] = []
            for evidence_index, evidence in enumerate(evidence_list):
                location = f"questions[{index}].evidence_list[{evidence_index}]"
                canonical_url = _canonical_url(evidence["url"])
                document = documents_by_url.get(canonical_url)
                if document is None:
                    raise MultiHopSchemaError(f"{location}: URL is absent from corpus: {evidence['url']}")

                for field in ("title", "author", "source", "category", "published_at"):
                    if evidence[field] != getattr(document, field):
                        raise MultiHopSchemaError(
                            f"{location}.{field}: does not match corpus document {document.id}"
                        )
                if _official_normalize(evidence["fact"]) not in _official_normalize(document.body):
                    raise MultiHopSchemaError(
                        f"{location}.fact: fact is not contained in corpus document {document.id}"
                    )
                gold_evidence.append(
                    GoldEvidence(
                        title=evidence["title"],
                        author=evidence["author"],
                        url=evidence["url"],
                        source=evidence["source"],
                        category=evidence["category"],
                        published_at=evidence["published_at"],
                        fact=evidence["fact"],
                        document_id=document.id,
                    )
                )

            samples.append(
                BenchmarkSample(
                    id=sample_id,
                    source_index=index,
                    query=item["query"],
                    ground_truth_answer=item["answer"],
                    gold_evidence=tuple(gold_evidence),
                    metadata={
                        "question_type": item["question_type"],
                        "evidence_count": len(gold_evidence),
                    },
                )
            )
        return samples

    def select_samples(
        self,
        limit: int | None,
        *,
        seed: int = DEFAULT_SELECTION_SEED,
        start_index: int = 0,
    ) -> list[BenchmarkSample]:
        """Return a nested, deterministic prefix with weighted question-type stratification.

        Samples inside each stratum are ordered by a seeded SHA-256 key. A weighted
        fair queue then interleaves the strata in their full-dataset proportions.
        Consequently the smoke, validation, and small sets are stable prefixes of
        the same ordering instead of three independently sampled sets.
        """

        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative or None")
        if start_index < 0:
            raise ValueError("start_index must be non-negative")

        samples = self.load_samples()
        strata: dict[str, list[BenchmarkSample]] = defaultdict(list)
        for sample in samples:
            strata[str(sample.metadata["question_type"])].append(sample)

        seed_bytes = str(seed).encode("ascii")
        for group in strata.values():
            group.sort(
                key=lambda sample: (
                    hashlib.sha256(seed_bytes + b":" + sample.id.encode("ascii")).digest(),
                    sample.id,
                )
            )

        total = len(samples)
        selected_by_type = {question_type: 0 for question_type in strata}
        ordering: list[BenchmarkSample] = []
        while len(ordering) < total:
            candidates = [
                question_type
                for question_type, group in strata.items()
                if selected_by_type[question_type] < len(group)
            ]
            question_type = min(
                candidates,
                key=lambda current: (
                    (selected_by_type[current] + 1) * total / len(strata[current]),
                    hashlib.sha256(seed_bytes + b":stratum:" + current.encode("utf-8")).digest(),
                    current,
                ),
            )
            position = selected_by_type[question_type]
            ordering.append(strata[question_type][position])
            selected_by_type[question_type] += 1

        stop = None if limit is None else start_index + limit
        return ordering[start_index:stop]

    def validate(self) -> dict[str, Any]:
        questions = self._load_questions()
        documents = self._load_documents()

        canonical_document_urls = [_canonical_url(item["url"]) for item in documents]
        document_url_counts = Counter(canonical_document_urls)
        documents_by_url = {
            url: documents[index]
            for index, url in enumerate(canonical_document_urls)
            if document_url_counts[url] == 1
        }

        sample_ids = [_stable_id("query", item["query"]) for item in questions]
        document_ids = [_stable_id("doc", url) for url in canonical_document_urls]
        query_counts = Counter(item["query"] for item in questions)
        sample_id_counts = Counter(sample_ids)
        document_id_counts = Counter(document_ids)
        question_types = Counter(item["question_type"] for item in questions)
        evidence_counts = [len(item["evidence_list"]) for item in questions]

        missing_evidence_documents = 0
        ambiguous_evidence_documents = 0
        evidence_metadata_mismatches = 0
        evidence_fact_mismatches = 0
        repeated_document_references = 0
        duplicate_evidence_items = 0
        referenced_urls: set[str] = set()
        issue_examples: list[str] = []

        def note(message: str) -> None:
            if len(issue_examples) < 20:
                issue_examples.append(message)

        null_queries_with_evidence = 0
        non_null_queries_without_evidence = 0
        for question_index, question in enumerate(questions):
            evidence_list = question["evidence_list"]
            if question["question_type"] == "null_query" and evidence_list:
                null_queries_with_evidence += 1
                note(f"questions[{question_index}] is null_query but has evidence")
            if question["question_type"] != "null_query" and not evidence_list:
                non_null_queries_without_evidence += 1
                note(f"questions[{question_index}] is non-null but has no evidence")

            evidence_urls = [_canonical_url(item["url"]) for item in evidence_list]
            # Multiple distinct facts may intentionally come from one document.
            # Report those repeated document references, but only treat an exact
            # URL+fact repetition as a duplicate integrity issue.
            repeated_document_references += len(evidence_urls) - len(set(evidence_urls))
            evidence_keys = [
                (canonical_url, _official_normalize(evidence["fact"]))
                for evidence, canonical_url in zip(evidence_list, evidence_urls, strict=True)
            ]
            duplicate_evidence_items += len(evidence_keys) - len(set(evidence_keys))
            for evidence_index, (evidence, canonical_url) in enumerate(
                zip(evidence_list, evidence_urls, strict=True)
            ):
                referenced_urls.add(canonical_url)
                location = f"questions[{question_index}].evidence_list[{evidence_index}]"
                count = document_url_counts.get(canonical_url, 0)
                if count == 0:
                    missing_evidence_documents += 1
                    note(f"{location} has no corpus document")
                    continue
                if count > 1:
                    ambiguous_evidence_documents += 1
                    note(f"{location} maps to {count} corpus documents")
                    continue
                document = documents_by_url[canonical_url]
                mismatched_fields = [
                    field
                    for field in ("title", "author", "source", "category", "published_at")
                    if evidence[field] != document[field]
                ]
                if mismatched_fields:
                    evidence_metadata_mismatches += 1
                    note(f"{location} metadata mismatch: {', '.join(mismatched_fields)}")
                if _official_normalize(evidence["fact"]) not in _official_normalize(document["body"]):
                    evidence_fact_mismatches += 1
                    note(f"{location}.fact is absent from its corpus document")

        duplicate_query_count = sum(count - 1 for count in query_counts.values() if count > 1)
        duplicate_sample_id_count = sum(count - 1 for count in sample_id_counts.values() if count > 1)
        duplicate_document_url_count = sum(count - 1 for count in document_url_counts.values() if count > 1)
        duplicate_document_id_count = sum(count - 1 for count in document_id_counts.values() if count > 1)
        evidence_count = sum(evidence_counts)
        orphan_document_count = len(set(canonical_document_urls) - referenced_urls)

        issue_count = sum(
            (
                duplicate_query_count,
                duplicate_sample_id_count,
                duplicate_document_url_count,
                duplicate_document_id_count,
                missing_evidence_documents,
                ambiguous_evidence_documents,
                evidence_metadata_mismatches,
                evidence_fact_mismatches,
                duplicate_evidence_items,
                null_queries_with_evidence,
                non_null_queries_without_evidence,
            )
        )
        valid = issue_count == 0
        evidence_average = evidence_count / len(questions) if questions else None
        summary: dict[str, Any] = {
            "schema_version": 1,
            "valid": valid,
            "official_complete": (
                valid and len(questions) == OFFICIAL_QUERY_COUNT and len(documents) == OFFICIAL_DOCUMENT_COUNT
            ),
            "expected": {
                "query_count": OFFICIAL_QUERY_COUNT,
                "document_count": OFFICIAL_DOCUMENT_COUNT,
            },
            "queries": {
                "count": len(questions),
                "unique_id_count": len(sample_id_counts),
                "duplicate_query_count": duplicate_query_count,
                "duplicate_id_count": duplicate_sample_id_count,
                "question_types": dict(sorted(question_types.items())),
                "null_query_count": question_types.get("null_query", 0),
                "null_queries_with_evidence": null_queries_with_evidence,
                "non_null_queries_without_evidence": non_null_queries_without_evidence,
            },
            "documents": {
                "count": len(documents),
                "unique_id_count": len(document_id_counts),
                "unique_url_count": len(document_url_counts),
                "duplicate_url_count": duplicate_document_url_count,
                "duplicate_id_count": duplicate_document_id_count,
                "referenced_count": len(referenced_urls & set(canonical_document_urls)),
                "orphan_count": orphan_document_count,
                "missing_author_count": sum(not item["author"] for item in documents),
            },
            "evidence": {
                "count": evidence_count,
                "per_query_min": min(evidence_counts) if evidence_counts else None,
                "per_query_max": max(evidence_counts) if evidence_counts else None,
                "per_query_average": evidence_average,
                "missing_document_count": missing_evidence_documents,
                "ambiguous_document_count": ambiguous_evidence_documents,
                "metadata_mismatch_count": evidence_metadata_mismatches,
                "fact_mismatch_count": evidence_fact_mismatches,
                "repeated_document_reference_count": repeated_document_references,
                "exact_duplicate_within_query_count": duplicate_evidence_items,
                "missing_author_count": sum(
                    not item["author"] for question in questions for item in question["evidence_list"]
                ),
            },
            "issues": {"count": issue_count, "examples": issue_examples},
        }
        return summary

    def write_validation_report(self, path: str | Path) -> Path:
        destination = Path(path)
        atomic_write_text(destination, validation_report_markdown(self.validate()))
        return destination

    def export_corpus(self, directory: str | Path) -> dict[str, Any]:
        """Export deterministic UTF-8 upload files without mutating the upstream corpus."""

        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, Any]] = []
        for document in self.load_corpus():
            content = _render_document(document)
            output_path = destination / document.upload_filename
            atomic_write_text(output_path, content)
            entries.append(
                {
                    "id": document.id,
                    "source_index": document.source_index,
                    "filename": document.upload_filename,
                    "title": document.title,
                    "url": document.url,
                    "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                }
            )
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "document_count": len(entries),
            "filename_contract": "<canonical_document_id>.txt",
            "documents": entries,
        }
        atomic_write_json(destination / "manifest.json", manifest)
        return manifest


def validation_report_markdown(summary: dict[str, Any]) -> str:
    queries = summary["queries"]
    documents = summary["documents"]
    evidence = summary["evidence"]
    status = "PASS" if summary["valid"] else "FAIL"
    official_status = "YES" if summary["official_complete"] else "NO"
    average = evidence["per_query_average"]
    average_text = "null" if average is None else f"{average:.4f}"
    evidence_range = f"{evidence['per_query_min']} / {average_text} / {evidence['per_query_max']}"
    repeated_document_count = evidence["repeated_document_reference_count"]

    lines = [
        "# MultiHop-RAG Dataset Validation",
        "",
        f"**Integrity status:** {status}",
        "",
        f"**Complete official dataset:** {official_status}",
        "",
        "## Counts",
        "",
        "| Item | Actual | Official expected |",
        "|---|---:|---:|",
        f"| Queries | {queries['count']} | {summary['expected']['query_count']} |",
        f"| Documents | {documents['count']} | {summary['expected']['document_count']} |",
        f"| Evidence facts | {evidence['count']} | n/a |",
        "",
        "## Question Types",
        "",
        "| Type | Count |",
        "|---|---:|",
    ]
    for question_type, count in queries["question_types"].items():
        lines.append(f"| `{question_type}` | {count} |")

    lines.extend(
        [
            "",
            "## Evidence and Document Mapping",
            "",
            "| Check | Count |",
            "|---|---:|",
            f"| Evidence per query (min / avg / max) | {evidence_range} |",
            f"| Missing corpus document | {evidence['missing_document_count']} |",
            f"| Ambiguous corpus document | {evidence['ambiguous_document_count']} |",
            f"| Metadata mismatch | {evidence['metadata_mismatch_count']} |",
            f"| Fact not contained in mapped document | {evidence['fact_mismatch_count']} |",
            f"| Repeated document reference within a query (allowed) | {repeated_document_count} |",
            f"| Exact duplicate evidence within a query | {evidence['exact_duplicate_within_query_count']} |",
            f"| Unreferenced corpus documents | {documents['orphan_count']} |",
            "",
            "## Duplicates and Anomalies",
            "",
            "| Check | Count |",
            "|---|---:|",
            f"| Duplicate queries | {queries['duplicate_query_count']} |",
            f"| Duplicate query IDs | {queries['duplicate_id_count']} |",
            f"| Duplicate document URLs | {documents['duplicate_url_count']} |",
            f"| Duplicate document IDs | {documents['duplicate_id_count']} |",
            f"| `null_query` with evidence | {queries['null_queries_with_evidence']} |",
            f"| Non-null query without evidence | {queries['non_null_queries_without_evidence']} |",
            f"| Total integrity issues | {summary['issues']['count']} |",
        ]
    )
    if summary["issues"]["examples"]:
        lines.extend(["", "### Issue Examples", ""])
        lines.extend(f"- {example}" for example in summary["issues"]["examples"])
    lines.extend(
        [
            "",
            "`null_query` records intentionally have no gold evidence. They remain in generation",
            "experiments and are excluded only from retrieval metrics.",
            "",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "DEFAULT_SELECTION_SEED",
    "MultiHopAdapter",
    "MultiHopSchemaError",
    "OFFICIAL_DOCUMENT_COUNT",
    "OFFICIAL_QUERY_COUNT",
    "validation_report_markdown",
]
