"""Persistent review workflow for manually uploaded dataset records."""

import hashlib
import json
import mimetypes
import os
import re
import shutil
import sqlite3
import subprocess
import unicodedata
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from src.agent.issue_logging import get_issue_logger
from src.agent.ingestion.ocr import ExtractedDatasetDocument
from src.agent.rag.prompts import (
    _LEARNED_END,
    _LEARNED_START,
    build_category_guidance,
    category_extraction_prompt_path,
    upsert_category_extraction_prompt,
)
from src.agent.settings import (
    DATASET_DIR,
    PROMPTS_DIR,
    UPLOAD_AUDIT_FILE,
    UPLOAD_DB_PATH,
    UPLOAD_DIR,
)

issue_logger = get_issue_logger()

_OPEN_FILE_EXPLICIT_PATTERN = re.compile(
    r"^(?:(?:please|can you|could you)\s+)?"
    r"(?:open|read|show|view)\s+(?:the\s+)?(?:file|document|pdf|attachment)\s+(.+)$"
    r"|^(?:(?:hãy|vui lòng|làm ơn|giúp tôi)\s+)?"
    r"(?:mở|đọc|xem)\s+(?:tài liệu|tệp|hồ sơ|file|pdf)\s+(.+)$",
    re.IGNORECASE,
)
_OPEN_FILE_BARE_PATTERN = re.compile(
    r"^(?:(?:please|can you|could you)\s+)?open\s+(.+)$"
    r"|^(?:(?:hãy|vui lòng|làm ơn|giúp tôi)\s+)?mở\s+(.+)$",
    re.IGNORECASE,
)
_TIMESTAMPED_HASH_PATTERN = re.compile(
    r"^20\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])"
    r"(?:[01]\d|2[0-3])[0-5]\d[0-5]\d[0-9a-fA-F]{12,}$"
)


def _upload_category_slug(category: str | None) -> str:
    return _safe_slug(category or "") or "uncategorized"


def _timestamp_prefix(value: datetime | str | None = None) -> str:
    dt: datetime | None = None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str) and value.strip():
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            dt = None
    if dt is None:
        dt = datetime.now(timezone.utc)
    elif dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y%m%d%H%M%S")


def _generate_import_id(created_at: datetime | None = None) -> str:
    return f"{_timestamp_prefix(created_at)}{uuid.uuid4().hex[:12]}"


def _upload_folder_name(import_id: str, created_at: str | None = None) -> str:
    if _TIMESTAMPED_HASH_PATTERN.match(import_id):
        return import_id
    return f"{_timestamp_prefix(created_at)}{import_id[:12]}"


def parse_open_file_command(question: str) -> tuple[str, bool] | None:
    """Parse an 'Open <filename>' or Vietnamese 'Mở <tài liệu>' command."""
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFC", question or "").strip())
    if not text:
        return None
    explicit_match = _OPEN_FILE_EXPLICIT_PATTERN.match(text)
    if explicit_match:
        target = _clean_open_target(explicit_match.group(1) or explicit_match.group(2))
        return (target, True) if target else None
    bare_match = _OPEN_FILE_BARE_PATTERN.match(text)
    if bare_match:
        target = _clean_open_target(bare_match.group(1) or bare_match.group(2))
        return (target, False) if target else None
    return None


def _clean_open_target(raw: str) -> str:
    value = raw.strip().rstrip(".!?")
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        value = value[1:-1].strip()
    return value.strip()


def _fold_vietnamese(value: str) -> str:
    normalized = unicodedata.normalize("NFC", value or "")
    replaced = normalized.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", replaced)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _normalize_lookup(value: str) -> str:
    folded = unicodedata.normalize("NFC", value or "").casefold()
    cleaned = re.sub(r"[^\w]+", " ", folded).replace("_", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_lookup_folded(value: str) -> str:
    return _normalize_lookup(_fold_vietnamese(value))


def _guess_media_type(filename: str, media_type: str | None = None) -> str:
    if media_type and media_type != "application/octet-stream":
        return media_type
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or media_type or "application/octet-stream"


class ManualUploadStore:
    def __init__(
        self,
        database_path: Path = UPLOAD_DB_PATH,
        upload_dir: Path = UPLOAD_DIR,
        dataset_dir: Path = DATASET_DIR,
        audit_file: Path = UPLOAD_AUDIT_FILE,
        prompts_dir: Path | None = None,
    ):
        self.database_path = Path(database_path)
        self.upload_dir = Path(upload_dir)
        self.dataset_dir = Path(dataset_dir)
        self.audit_file = Path(audit_file)
        if prompts_dir is not None:
            self.prompts_dir = Path(prompts_dir)
        elif self.dataset_dir.resolve() == DATASET_DIR.resolve():
            self.prompts_dir = Path(PROMPTS_DIR)
        else:
            self.prompts_dir = self.dataset_dir.parent / "prompts"
        self.initialize()

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS dataset_imports (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    original_path TEXT NOT NULL,
                    media_type TEXT,
                    content_sha256 TEXT NOT NULL,
                    record_key TEXT NOT NULL,
                    extracted_json TEXT NOT NULL,
                    current_json TEXT,
                    changes_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    reviewed_at TEXT,
                    reviewer TEXT,
                    review_reason TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_dataset_imports_status
                    ON dataset_imports(status);
                CREATE TABLE IF NOT EXISTS approved_dataset_records (
                    record_key TEXT PRIMARY KEY,
                    document_json TEXT NOT NULL,
                    output_path TEXT NOT NULL,
                    import_id TEXT,
                    source_filename TEXT,
                    original_path TEXT,
                    media_type TEXT,
                    approved_at TEXT NOT NULL,
                    approved_by TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS upload_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    import_id TEXT NOT NULL,
                    event TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._ensure_column(connection, "dataset_imports", "media_type", "TEXT")
            self._ensure_column(connection, "approved_dataset_records", "import_id", "TEXT")
            self._ensure_column(
                connection, "approved_dataset_records", "source_filename", "TEXT"
            )
            self._ensure_column(
                connection, "approved_dataset_records", "original_path", "TEXT"
            )
            self._ensure_column(
                connection, "approved_dataset_records", "media_type", "TEXT"
            )
            self._backfill_file_links(connection)
            self._migrate_approved_filenames(connection)
            self._migrate_upload_paths(connection)
        try:
            self.sync_missing_category_prompts()
        except Exception as exc:
            issue_logger.warning(
                "Category prompt sync skipped during initialization: %s",
                type(exc).__name__,
            )

    def list_approved_documents(self, category: str) -> list[dict]:
        target_slug = (category or "").strip().casefold()
        if not target_slug:
            return []
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT document_json FROM approved_dataset_records ORDER BY approved_at ASC"
            ).fetchall()
        docs: list[dict] = []
        for row in rows:
            try:
                doc = json.loads(row["document_json"])
            except (TypeError, ValueError):
                continue
            if str(doc.get("category") or "").strip().casefold() == target_slug:
                docs.append(doc)
        return docs

    def list_approved_learning_instructions(self, category: str) -> list[dict]:
        target_slug = (category or "").strip().casefold()
        if not target_slug:
            return []
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT a.document_json, i.review_reason
                FROM approved_dataset_records a
                LEFT JOIN dataset_imports i ON i.id = a.import_id
                ORDER BY a.approved_at ASC
                """
            ).fetchall()
        instructions: list[dict] = []
        for row in rows:
            reason = str(row["review_reason"] or "").strip()
            if not reason:
                continue
            try:
                doc = json.loads(row["document_json"])
            except (TypeError, ValueError):
                continue
            if str(doc.get("category") or "").strip().casefold() == target_slug:
                instructions.append({"instruction": reason, "document": doc})
        return instructions

    def sync_category_prompt(self, category: str) -> Path | None:
        docs = self.list_approved_documents(category)
        if not docs:
            return None
        instructions = self.list_approved_learning_instructions(category)
        return upsert_category_extraction_prompt(
            category,
            docs,
            prompts_dir=self.prompts_dir,
            reviewer_instructions=instructions,
        )

    def sync_missing_category_prompts(self) -> list[Path]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT a.document_json, i.review_reason
                FROM approved_dataset_records a
                LEFT JOIN dataset_imports i ON i.id = a.import_id
                ORDER BY a.approved_at ASC
                """
            ).fetchall()
        grouped: dict[str, list[dict]] = {}
        grouped_instructions: dict[str, list[dict]] = {}
        for row in rows:
            try:
                doc = json.loads(row["document_json"])
            except (TypeError, ValueError):
                continue
            slug = str(doc.get("category") or "").strip().casefold()
            if not slug:
                continue
            grouped.setdefault(slug, []).append(doc)
            reason = str(row["review_reason"] or "").strip()
            if reason:
                grouped_instructions.setdefault(slug, []).append(
                    {"instruction": reason, "document": doc}
                )

        created: list[Path] = []
        for slug, docs in grouped.items():
            path = category_extraction_prompt_path(slug, prompts_dir=self.prompts_dir)
            if path is None:
                continue
            instructions = grouped_instructions.get(slug)
            if path.is_file():
                expected_block = (
                    f"{_LEARNED_START}\n"
                    f"{build_category_guidance(slug, docs, reviewer_instructions=instructions)}\n"
                    f"{_LEARNED_END}"
                )
                try:
                    existing_text = path.read_text(encoding="utf-8")
                except OSError:
                    existing_text = ""
                if expected_block in existing_text:
                    continue
            updated = upsert_category_extraction_prompt(
                slug,
                docs,
                prompts_dir=self.prompts_dir,
                reviewer_instructions=instructions,
            )
            if updated is not None:
                created.append(updated)
        return created

    @staticmethod
    def _ensure_column(
        connection: sqlite3.Connection,
        table: str,
        column: str,
        definition: str,
    ) -> None:
        existing = {
            row["name"]
            for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in existing:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def _backfill_file_links(self, connection: sqlite3.Connection) -> None:
        import_rows = connection.execute(
            "SELECT id, filename, media_type FROM dataset_imports "
            "WHERE media_type IS NULL OR media_type = ''"
        ).fetchall()
        for row in import_rows:
            connection.execute(
                "UPDATE dataset_imports SET media_type = ? WHERE id = ?",
                (_guess_media_type(row["filename"]), row["id"]),
            )

        approved_rows = connection.execute(
            "SELECT record_key, import_id, source_filename, original_path, media_type "
            "FROM approved_dataset_records "
            "WHERE import_id IS NULL OR source_filename IS NULL "
            "OR original_path IS NULL OR media_type IS NULL"
        ).fetchall()
        for approved in approved_rows:
            import_row = connection.execute(
                """
                SELECT id, filename, original_path, media_type
                FROM dataset_imports
                WHERE record_key = ? AND status = 'approved'
                ORDER BY reviewed_at DESC
                LIMIT 1
                """,
                (approved["record_key"],),
            ).fetchone()
            if not import_row:
                continue
            connection.execute(
                """
                UPDATE approved_dataset_records
                SET import_id = ?, source_filename = ?, original_path = ?, media_type = ?
                WHERE record_key = ?
                """,
                (
                    import_row["id"],
                    import_row["filename"],
                    import_row["original_path"],
                    _guess_media_type(
                        import_row["filename"], import_row["media_type"]
                    ),
                    approved["record_key"],
                ),
            )

    def find_duplicate_by_sha256(
        self, content_sha256: str, category: str | None = None
    ) -> dict | None:
        if not content_sha256:
            return None
        target_category = (category or "").strip().casefold()
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM dataset_imports
                WHERE content_sha256 = ? AND status IN ('pending', 'approved')
                ORDER BY CASE status WHEN 'approved' THEN 0 ELSE 1 END, created_at DESC
                """,
                (content_sha256,),
            ).fetchall()
            for row in rows:
                if target_category:
                    try:
                        extracted = json.loads(row["extracted_json"])
                    except (TypeError, ValueError):
                        continue
                    row_category = str(extracted.get("category") or "").strip().casefold()
                    if row_category != target_category:
                        continue
                if row["status"] == "approved":
                    active = connection.execute(
                        "SELECT 1 FROM approved_dataset_records WHERE import_id = ? LIMIT 1",
                        (row["id"],),
                    ).fetchone()
                    if not active:
                        continue
                return self._serialize_import(row)
        return None

    def create_import(
        self,
        filename: str,
        content: bytes,
        document: ExtractedDatasetDocument,
        media_type: str | None = None,
    ) -> dict:
        created_at_dt = datetime.now(timezone.utc)
        created_at = created_at_dt.isoformat()
        import_id = _generate_import_id(created_at_dt)
        safe_name = self._safe_filename(filename)
        resolved_media_type = _guess_media_type(safe_name, media_type)
        content_sha256 = hashlib.sha256(content).hexdigest()
        category_slug = _upload_category_slug(document.category)
        target_dir = self.upload_dir / category_slug / import_id
        target_dir.mkdir(parents=True, exist_ok=False)
        original_path = target_dir / safe_name
        original_path.write_bytes(content)
        extracted = document.model_dump(mode="json")
        target_category = str(extracted.get("category") or "").strip().casefold()
        replaced_pending: list[tuple[str, str | None]] = []

        with self._connect() as connection:
            pending_rows = connection.execute(
                """
                SELECT id, original_path, extracted_json
                FROM dataset_imports
                WHERE status = 'pending' AND record_key = ?
                """,
                (document.record_key,),
            ).fetchall()
            for pending_row in pending_rows:
                try:
                    pending_doc = json.loads(pending_row["extracted_json"])
                except (TypeError, ValueError):
                    continue
                pending_category = (
                    str(pending_doc.get("category") or "").strip().casefold()
                )
                if pending_category != target_category:
                    continue
                connection.execute(
                    "DELETE FROM dataset_imports WHERE id = ?",
                    (pending_row["id"],),
                )
                replaced_pending.append(
                    (pending_row["id"], pending_row["original_path"])
                )
                self._audit_locked(
                    connection,
                    import_id,
                    "replaced_pending",
                    "system",
                    {
                        "replaced_import_id": pending_row["id"],
                        "record_key": document.record_key,
                    },
                )

            row = connection.execute(
                "SELECT document_json FROM approved_dataset_records WHERE record_key = ?",
                (document.record_key,),
            ).fetchone()
            current = json.loads(row["document_json"]) if row else None
            changes = diff_records(current, extracted)
            connection.execute(
                """
                INSERT INTO dataset_imports (
                    id, filename, original_path, media_type, content_sha256,
                    record_key, extracted_json, current_json, changes_json,
                    status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    import_id,
                    safe_name,
                    str(original_path),
                    resolved_media_type,
                    content_sha256,
                    document.record_key,
                    json.dumps(extracted, ensure_ascii=False),
                    json.dumps(current, ensure_ascii=False) if current else None,
                    json.dumps(changes, ensure_ascii=False),
                    created_at,
                ),
            )
            self._audit_locked(
                connection,
                import_id,
                "extracted",
                "system",
                {
                    "record_key": document.record_key,
                    "filename": safe_name,
                    "content_sha256": content_sha256,
                    "change_count": len(changes),
                },
            )
        for old_id, old_path in replaced_pending:
            self._remove_upload_artifact(old_id, old_path)
        result = self.get_import(import_id)
        if result is not None:
            result["replaced_pending_count"] = len(replaced_pending)
        return result

    def list_imports(self, status: str | None = None) -> list[dict]:
        query = "SELECT * FROM dataset_imports"
        params: tuple = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        query += " ORDER BY created_at DESC"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [self._serialize_import(row) for row in rows]

    def get_import(self, import_id: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM dataset_imports WHERE id = ?", (import_id,)
            ).fetchone()
        return self._serialize_import(row) if row else None

    def get_import_file(self, import_id: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM dataset_imports WHERE id = ?", (import_id,)
            ).fetchone()
            approved = (
                connection.execute(
                    "SELECT output_path FROM approved_dataset_records WHERE import_id = ?",
                    (import_id,),
                ).fetchone()
                if row
                else None
            )
        if not row or row["status"] == "rejected":
            return None
        extracted = json.loads(row["extracted_json"])
        resolved_path = self._resolve_upload_path(
            row["id"],
            row["filename"],
            row["original_path"],
            category=extracted.get("category"),
        )
        if resolved_path is None:
            return None
        return {
            "import_id": row["id"],
            "filename": row["filename"],
            "media_type": _guess_media_type(row["filename"], row["media_type"]),
            "original_path": str(resolved_path),
            "title": extracted.get("title", Path(row["filename"]).stem),
            "record_key": row["record_key"],
            "category": extracted.get("category", ""),
            "status": row["status"],
            "url": f"/datasets/imports/{row['id']}/file",
            "output_path": approved["output_path"] if approved else None,
        }

    def list_openable_files(self) -> list[dict]:
        with self._connect() as connection:
            approved_rows = connection.execute(
                """
                SELECT a.record_key, a.document_json, a.output_path,
                       a.import_id, a.source_filename, a.original_path,
                       a.media_type, a.approved_at AS sort_time
                FROM approved_dataset_records a
                ORDER BY a.approved_at DESC
                """
            ).fetchall()
            pending_rows = connection.execute(
                """
                SELECT id, filename, original_path, media_type, record_key,
                       extracted_json, status, created_at AS sort_time
                FROM dataset_imports
                WHERE status = 'pending'
                ORDER BY created_at DESC
                """
            ).fetchall()

        results: list[dict] = []
        seen_imports: set[str] = set()
        for row in approved_rows:
            import_id = row["import_id"]
            filename = row["source_filename"]
            if not import_id or not filename:
                continue
            document = json.loads(row["document_json"])
            resolved_path = self._resolve_upload_path(
                import_id,
                filename,
                row["original_path"],
                category=document.get("category"),
            )
            if resolved_path is None:
                continue
            seen_imports.add(import_id)
            results.append(
                {
                    "import_id": import_id,
                    "filename": filename,
                    "media_type": _guess_media_type(filename, row["media_type"]),
                    "original_path": str(resolved_path),
                    "title": document.get("title", Path(filename).stem),
                    "record_key": row["record_key"],
                    "category": document.get("category", ""),
                    "status": "approved",
                    "url": f"/datasets/imports/{import_id}/file",
                    "output_path": row["output_path"],
                }
            )
        for row in pending_rows:
            if row["id"] in seen_imports:
                continue
            extracted = json.loads(row["extracted_json"])
            resolved_path = self._resolve_upload_path(
                row["id"],
                row["filename"],
                row["original_path"],
                category=extracted.get("category"),
            )
            if resolved_path is None:
                continue
            results.append(
                {
                    "import_id": row["id"],
                    "filename": row["filename"],
                    "media_type": _guess_media_type(
                        row["filename"], row["media_type"]
                    ),
                    "original_path": str(resolved_path),
                    "title": extracted.get("title", Path(row["filename"]).stem),
                    "record_key": row["record_key"],
                    "category": extracted.get("category", ""),
                    "status": row["status"],
                    "url": f"/datasets/imports/{row['id']}/file",
                    "output_path": None,
                }
            )
        return results

    def find_uploaded_files(self, query: str) -> list[dict]:
        cleaned = _clean_open_target(query)
        if not cleaned:
            return []
        query_lower = unicodedata.normalize("NFC", cleaned).casefold()
        query_norm = _normalize_lookup(cleaned)
        query_folded = _normalize_lookup_folded(cleaned)
        query_tokens = [token for token in query_norm.split() if token]
        query_folded_tokens = [token for token in query_folded.split() if token]
        if not query_norm:
            return []

        candidates = self.list_openable_files()
        scored: list[tuple[tuple[float, int, int, int], dict]] = []
        for idx, item in enumerate(candidates):
            filename = item["filename"]
            stem = Path(filename).stem
            title = item.get("title", "")
            record_key = item.get("record_key", "")
            filename_lower = unicodedata.normalize("NFC", filename).casefold()
            stem_lower = unicodedata.normalize("NFC", stem).casefold()
            stem_norm = _normalize_lookup(stem)
            title_norm = _normalize_lookup(title)
            record_norm = _normalize_lookup(record_key)
            filename_norm = _normalize_lookup(filename)
            stem_folded = _normalize_lookup_folded(stem)
            title_folded = _normalize_lookup_folded(title)
            record_folded = _normalize_lookup_folded(record_key)
            filename_folded = _normalize_lookup_folded(filename)
            status_rank = 0 if item["status"] == "approved" else 1

            tier: float | None = None
            length_diff = 0
            if filename_lower == query_lower:
                tier = 0
            elif stem_lower == query_lower:
                tier = 1
            elif query_norm in {stem_norm, title_norm, record_norm}:
                tier = 2
            elif query_folded and query_folded in {
                stem_folded,
                title_folded,
                record_folded,
            }:
                tier = 2.5
            elif (
                query_norm in stem_norm
                or query_norm in title_norm
                or query_norm in filename_norm
            ):
                tier = 3
                length_diff = min(
                    abs(len(value) - len(query_norm))
                    for value in (stem_norm, title_norm, filename_norm)
                    if query_norm in value
                )
            elif query_folded and (
                query_folded in stem_folded
                or query_folded in title_folded
                or query_folded in filename_folded
            ):
                tier = 3.5
                length_diff = min(
                    abs(len(value) - len(query_folded))
                    for value in (stem_folded, title_folded, filename_folded)
                    if query_folded in value
                )
            elif query_tokens and all(
                token in f"{stem_norm} {title_norm} {filename_norm}".split()
                for token in query_tokens
            ):
                tier = 4
                length_diff = abs(len(stem_norm) - len(query_norm))
            elif query_folded_tokens and all(
                token in f"{stem_folded} {title_folded} {filename_folded}".split()
                for token in query_folded_tokens
            ):
                tier = 4.5
                length_diff = abs(len(stem_folded) - len(query_folded))

            if tier is not None:
                scored.append(((tier, status_rank, length_diff, idx), item))

        if not scored:
            return []
        scored.sort(key=lambda entry: entry[0])
        best_tier, best_status = scored[0][0][0], scored[0][0][1]
        return [
            item
            for (tier, status_rank, _, _), item in scored
            if tier == best_tier and status_rank == best_status
        ]

    def find_uploaded_file(self, query: str) -> dict | None:
        matches = self.find_uploaded_files(query)
        return matches[0] if matches else None

    def update_extracted(
        self,
        import_id: str,
        document: ExtractedDatasetDocument | dict,
        editor: str = "reviewer",
    ) -> dict:
        validated = (
            document
            if isinstance(document, ExtractedDatasetDocument)
            else ExtractedDatasetDocument.model_validate(document)
        )
        editor = re.sub(r"\s+", " ", editor).strip() or "reviewer"
        extracted = validated.model_dump(mode="json")

        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM dataset_imports WHERE id = ?", (import_id,)
            ).fetchone()
            if not row:
                raise KeyError(import_id)
            if row["status"] != "pending":
                raise ValueError(f"Import is already {row['status']}")

            try:
                old_doc = json.loads(row["extracted_json"])
            except (TypeError, ValueError):
                old_doc = {}
            old_category = old_doc.get("category")
            original_path = row["original_path"]
            if _upload_category_slug(old_category) != _upload_category_slug(
                validated.category
            ):
                current_file = self._resolve_upload_path(
                    import_id,
                    row["filename"],
                    row["original_path"],
                    category=old_category,
                )
                if current_file is not None:
                    safe_name = self._safe_filename(row["filename"])
                    folder_name = _upload_folder_name(import_id, row["created_at"])
                    destination = (
                        self.upload_dir
                        / _upload_category_slug(validated.category)
                        / folder_name
                        / safe_name
                    )
                    if destination.resolve() != current_file:
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(current_file, destination)
                        self._prune_empty_upload_dirs(current_file.parent)
                    original_path = str(destination)

            approved_row = connection.execute(
                "SELECT document_json FROM approved_dataset_records WHERE record_key = ?",
                (validated.record_key,),
            ).fetchone()
            current = json.loads(approved_row["document_json"]) if approved_row else None
            changes = diff_records(current, extracted)
            connection.execute(
                """
                UPDATE dataset_imports
                SET record_key = ?, extracted_json = ?, current_json = ?, changes_json = ?,
                    original_path = ?
                WHERE id = ?
                """,
                (
                    validated.record_key,
                    json.dumps(extracted, ensure_ascii=False),
                    json.dumps(current, ensure_ascii=False) if current else None,
                    json.dumps(changes, ensure_ascii=False),
                    original_path,
                    import_id,
                ),
            )
            self._audit_locked(
                connection,
                import_id,
                "edited",
                editor,
                {
                    "record_key": validated.record_key,
                    "change_count": len(changes),
                },
            )
        return self.get_import(import_id)

    def review(
        self,
        import_id: str,
        decision: str,
        reviewer: str,
        reason: str = "",
    ) -> dict:
        if decision not in {"approve", "reject"}:
            raise ValueError("decision must be approve or reject")
        reviewer = re.sub(r"\s+", " ", reviewer).strip()
        if not reviewer:
            raise ValueError("reviewer is required")

        approved_category: str | None = None
        cleanup_targets: list[tuple[str, str | None]] = []
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM dataset_imports WHERE id = ?", (import_id,)
            ).fetchone()
            if not row:
                raise KeyError(import_id)
            if row["status"] != "pending":
                matching_decision = (
                    decision == "approve" and row["status"] == "approved"
                ) or (decision == "reject" and row["status"] == "rejected")
                if matching_decision:
                    if decision == "reject":
                        if row["original_path"] or self._matching_upload_dirs(row["id"]):
                            self._remove_upload_artifact(row["id"], row["original_path"])
                        if row["original_path"]:
                            connection.execute(
                                "UPDATE dataset_imports SET original_path = '' WHERE id = ?",
                                (import_id,),
                            )
                        return self.get_import(import_id)
                    return self._serialize_import(row)
                raise ValueError(f"Import is already {row['status']}")

            reviewed_at = _utc_now()
            output_path = None
            if decision == "approve":
                document = json.loads(row["extracted_json"])
                approved_category = document.get("category")
                resolved_media_type = _guess_media_type(
                    row["filename"], row["media_type"]
                )

                previous = connection.execute(
                    "SELECT output_path, import_id, original_path "
                    "FROM approved_dataset_records WHERE record_key = ?",
                    (row["record_key"],),
                ).fetchone()
                output_path = self._dataset_output_path(document, row["filename"])
                previous_path = (
                    self._inside_dataset(Path(previous["output_path"]))
                    if previous
                    else None
                )
                conflicting_record = connection.execute(
                    """
                    SELECT record_key FROM approved_dataset_records
                    WHERE output_path = ? AND record_key != ?
                    """,
                    (str(output_path), row["record_key"]),
                ).fetchone()
                if conflicting_record or (
                    output_path.exists()
                    and (previous_path is None or previous_path != output_path.resolve())
                ):
                    raise ValueError(
                        f"Dataset filename already exists: {output_path.name}"
                    )
                self._write_dataset_document(document, output_path)
                if previous_path and previous_path != output_path.resolve():
                    old_path = previous_path
                    if old_path.exists():
                        old_path.unlink()
                if (
                    previous
                    and previous["import_id"]
                    and previous["import_id"] != row["id"]
                ):
                    cleanup_targets.append(
                        (previous["import_id"], previous["original_path"])
                    )
                connection.execute(
                    """
                    INSERT INTO approved_dataset_records (
                        record_key, document_json, output_path, import_id,
                        source_filename, original_path, media_type,
                        approved_at, approved_by
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(record_key) DO UPDATE SET
                        document_json = excluded.document_json,
                        output_path = excluded.output_path,
                        import_id = excluded.import_id,
                        source_filename = excluded.source_filename,
                        original_path = excluded.original_path,
                        media_type = excluded.media_type,
                        approved_at = excluded.approved_at,
                        approved_by = excluded.approved_by
                    """,
                    (
                        row["record_key"],
                        json.dumps(document, ensure_ascii=False),
                        str(output_path),
                        row["id"],
                        row["filename"],
                        row["original_path"],
                        resolved_media_type,
                        reviewed_at,
                        reviewer,
                    ),
                )
            else:
                cleanup_targets.append((row["id"], row["original_path"]))

            status = "approved" if decision == "approve" else "rejected"
            if decision == "reject":
                connection.execute(
                    """
                    UPDATE dataset_imports
                    SET status = ?, reviewed_at = ?, reviewer = ?, review_reason = ?,
                        original_path = ''
                    WHERE id = ?
                    """,
                    (status, reviewed_at, reviewer, reason.strip(), import_id),
                )
            else:
                connection.execute(
                    """
                    UPDATE dataset_imports
                    SET status = ?, reviewed_at = ?, reviewer = ?, review_reason = ?
                    WHERE id = ?
                    """,
                    (status, reviewed_at, reviewer, reason.strip(), import_id),
                )
            self._audit_locked(
                connection,
                import_id,
                status,
                reviewer,
                {
                    "record_key": row["record_key"],
                    "reason": reason.strip(),
                    "output_path": str(output_path) if output_path else None,
                },
            )

        if cleanup_targets:
            with self._connect() as connection:
                for target_id, target_path in cleanup_targets:
                    still_active = connection.execute(
                        """
                        SELECT 1 FROM approved_dataset_records WHERE import_id = ?
                        UNION
                        SELECT 1 FROM dataset_imports
                        WHERE id = ? AND status = 'pending'
                        """,
                        (target_id, target_id),
                    ).fetchone()
                    if not still_active:
                        self._remove_upload_artifact(target_id, target_path)
        if decision == "approve" and approved_category:
            try:
                self.sync_category_prompt(approved_category)
            except Exception as exc:
                issue_logger.warning(
                    "Category prompt update failed for %s: %s",
                    approved_category,
                    type(exc).__name__,
                )
        return self.get_import(import_id)

    def compact_storage(self) -> dict:
        """Remove unreferenced upload artifacts and VACUUM the uploads database."""
        with self._connect() as connection:
            approved_rows = connection.execute(
                """
                SELECT import_id, source_filename, original_path, document_json
                FROM approved_dataset_records
                WHERE import_id IS NOT NULL
                """
            ).fetchall()
            pending_rows = connection.execute(
                """
                SELECT id, filename, original_path, extracted_json
                FROM dataset_imports
                WHERE status = 'pending'
                """
            ).fetchall()

        active_files: set[Path] = set()
        for row in approved_rows:
            filename = row["source_filename"] or ""
            try:
                doc = json.loads(row["document_json"])
            except (TypeError, ValueError):
                doc = {}
            resolved = self._resolve_upload_path(
                row["import_id"],
                filename,
                row["original_path"],
                category=doc.get("category"),
            )
            if resolved is not None:
                active_files.add(resolved)
        for row in pending_rows:
            try:
                doc = json.loads(row["extracted_json"])
            except (TypeError, ValueError):
                doc = {}
            resolved = self._resolve_upload_path(
                row["id"],
                row["filename"],
                row["original_path"],
                category=doc.get("category"),
            )
            if resolved is not None:
                active_files.add(resolved)

        removed_files = 0
        reclaimed_bytes = 0
        root = self.upload_dir.resolve()
        db_resolved = self.database_path.resolve()
        if root.is_dir():
            for entry in list(root.rglob("*")):
                if not entry.is_file():
                    continue
                try:
                    resolved = entry.resolve()
                except OSError:
                    continue
                if root not in resolved.parents or resolved == db_resolved:
                    continue
                if resolved in active_files:
                    continue
                removed_files += 1
                reclaimed_bytes += entry.stat().st_size
                entry.unlink()
            dirs = sorted(
                (entry for entry in root.rglob("*") if entry.is_dir()),
                key=lambda path: len(path.parts),
                reverse=True,
            )
            for directory in dirs:
                try:
                    resolved_dir = directory.resolve()
                except OSError:
                    continue
                if root not in resolved_dir.parents:
                    continue
                if not any(directory.iterdir()):
                    directory.rmdir()

        db_before = (
            self.database_path.stat().st_size if self.database_path.exists() else 0
        )
        vacuum_conn = sqlite3.connect(
            self.database_path, isolation_level=None, timeout=10
        )
        try:
            vacuum_conn.execute("VACUUM")
        finally:
            vacuum_conn.close()
        db_after = (
            self.database_path.stat().st_size if self.database_path.exists() else 0
        )
        return {
            "removed_files": removed_files,
            "reclaimed_upload_bytes": reclaimed_bytes,
            "db_bytes_before": db_before,
            "db_bytes_after": db_after,
        }

    def _prune_empty_upload_dirs(self, start_dir: Path) -> None:
        root = self.upload_dir.resolve()
        try:
            current = start_dir.resolve()
        except OSError:
            return
        while root in current.parents:
            if not current.is_dir():
                current = current.parent
                continue
            try:
                if any(current.iterdir()):
                    break
                current.rmdir()
            except OSError:
                break
            current = current.parent

    def _matching_upload_dirs(self, import_id: str) -> list[Path]:
        if not import_id:
            return []
        root = self.upload_dir.resolve()
        candidates: list[Path] = [self.upload_dir / import_id]
        candidates.extend(self.upload_dir.glob(f"*/{import_id}"))
        if not _TIMESTAMPED_HASH_PATTERN.match(import_id) and len(import_id) >= 12:
            candidates.extend(self.upload_dir.glob(f"*/*{import_id[:12]}"))
            candidates.extend(self.upload_dir.glob(f"*/*{import_id}"))
        seen: set[Path] = set()
        results: list[Path] = []
        for candidate in candidates:
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if root in resolved.parents and resolved.is_dir() and resolved not in seen:
                seen.add(resolved)
                results.append(resolved)
        return results

    def _remove_upload_artifact(
        self, import_id: str, stored_path: str | None = None
    ) -> tuple[int, int]:
        """Safely delete an upload file/directory strictly inside upload_dir."""
        root = self.upload_dir.resolve()
        removed_files = 0
        reclaimed_bytes = 0
        if stored_path:
            try:
                resolved_file = Path(stored_path).resolve()
            except OSError:
                resolved_file = None
            if (
                resolved_file is not None
                and root in resolved_file.parents
                and resolved_file.is_file()
            ):
                reclaimed_bytes += resolved_file.stat().st_size
                removed_files += 1
                try:
                    resolved_file.unlink()
                except OSError:
                    pass
                self._prune_empty_upload_dirs(resolved_file.parent)
        for import_dir in self._matching_upload_dirs(import_id):
            for child in import_dir.rglob("*"):
                if child.is_file():
                    reclaimed_bytes += child.stat().st_size
                    removed_files += 1
            shutil.rmtree(import_dir, ignore_errors=True)
            self._prune_empty_upload_dirs(import_dir.parent)
        return removed_files, reclaimed_bytes

    def list_audit_events(self, limit: int = 100) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM upload_audit ORDER BY id DESC LIMIT ?",
                (min(max(limit, 1), 500),),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "import_id": row["import_id"],
                "event": row["event"],
                "actor": row["actor"],
                "details": json.loads(row["details_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def metrics(self) -> dict:
        with self._connect() as connection:
            counts = dict(
                connection.execute(
                    """
                    SELECT status, COUNT(*) AS count
                    FROM dataset_imports
                    GROUP BY status
                    """
                ).fetchall()
            )
            approved = connection.execute(
                "SELECT COUNT(*) FROM approved_dataset_records"
            ).fetchone()[0]
        return {
            "approved_records": approved,
            "pending": counts.get("pending", 0),
            "approved_imports": counts.get("approved", 0),
            "rejected_imports": counts.get("rejected", 0),
        }

    def _dataset_output_path(self, document: dict, source_filename: str) -> Path:
        category = _safe_slug(document["category"])
        if not category:
            raise ValueError("category must contain letters or digits")
        source_stem = Path(self._safe_filename(source_filename)).stem
        filename = f"{source_stem or 'upload'}.txt"
        output_dir = self.dataset_dir / "record" / category
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir / filename

    def _migrate_approved_filenames(self, connection: sqlite3.Connection) -> None:
        approved_records = connection.execute(
            "SELECT record_key, document_json, output_path "
            "FROM approved_dataset_records"
        ).fetchall()
        for approved in approved_records:
            import_row = connection.execute(
                """
                SELECT filename
                FROM dataset_imports
                WHERE record_key = ? AND status = 'approved'
                ORDER BY reviewed_at DESC
                LIMIT 1
                """,
                (approved["record_key"],),
            ).fetchone()
            if not import_row:
                continue

            try:
                current_path = self._inside_dataset(Path(approved["output_path"]))
            except ValueError:
                # The database may have been moved from another checkout or machine.
                # Treat an old absolute path as missing and repair it to the
                # equivalent path in the current dataset directory.
                current_path = None
            document = json.loads(approved["document_json"])
            expected_path = self._dataset_output_path(
                document, import_row["filename"]
            )
            if current_path is not None and current_path == expected_path.resolve():
                continue
            if current_path is None or not current_path.exists():
                connection.execute(
                    """
                    UPDATE approved_dataset_records
                    SET output_path = ?
                    WHERE record_key = ?
                    """,
                    (str(expected_path), approved["record_key"]),
                )
                continue
            if expected_path.exists():
                raise ValueError(
                    f"Dataset filename already exists: {expected_path.name}"
                )

            os.replace(current_path, expected_path)
            connection.execute(
                """
                UPDATE approved_dataset_records
                SET output_path = ?
                WHERE record_key = ?
                """,
                (str(expected_path), approved["record_key"]),
            )

    def _migrate_upload_paths(self, connection: sqlite3.Connection) -> None:
        rows = connection.execute(
            """
            SELECT id, filename, original_path, extracted_json, created_at
            FROM dataset_imports
            WHERE status IN ('pending', 'approved')
            """
        ).fetchall()
        for row in rows:
            try:
                extracted = json.loads(row["extracted_json"])
            except (TypeError, ValueError):
                continue
            category = extracted.get("category")
            current_file = self._resolve_upload_path(
                row["id"],
                row["filename"],
                row["original_path"],
                category=category,
            )
            if current_file is None:
                continue
            category_slug = _upload_category_slug(category)
            folder_name = _upload_folder_name(row["id"], row["created_at"])
            safe_name = self._safe_filename(row["filename"])
            expected_path = self.upload_dir / category_slug / folder_name / safe_name
            if expected_path.exists() and expected_path.resolve() != current_file:
                folder_name = f"{_timestamp_prefix(row['created_at'])}{row['id']}"
                expected_path = (
                    self.upload_dir / category_slug / folder_name / safe_name
                )
            if current_file != expected_path.resolve():
                expected_path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(current_file, expected_path)
                self._prune_empty_upload_dirs(current_file.parent)
            expected_str = str(expected_path)
            if row["original_path"] != expected_str:
                connection.execute(
                    "UPDATE dataset_imports SET original_path = ? WHERE id = ?",
                    (expected_str, row["id"]),
                )
            connection.execute(
                """
                UPDATE approved_dataset_records
                SET original_path = ?
                WHERE import_id = ? AND (original_path IS NULL OR original_path != ?)
                """,
                (expected_str, row["id"], expected_str),
            )

        root = self.upload_dir.resolve()
        if root.is_dir():
            dirs = sorted(
                (entry for entry in root.rglob("*") if entry.is_dir()),
                key=lambda path: len(path.parts),
                reverse=True,
            )
            for directory in dirs:
                try:
                    resolved_dir = directory.resolve()
                    if root in resolved_dir.parents and not any(directory.iterdir()):
                        directory.rmdir()
                except OSError:
                    continue

    @staticmethod
    def _write_dataset_document(document: dict, output_path: Path) -> Path:
        content = render_dataset_document(document)
        temporary = output_path.with_suffix(".tmp")
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, output_path)
        return output_path

    def _audit_locked(
        self,
        connection: sqlite3.Connection,
        import_id: str,
        event: str,
        actor: str,
        details: dict,
    ) -> None:
        created_at = _utc_now()
        connection.execute(
            """
            INSERT INTO upload_audit (
                import_id, event, actor, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (import_id, event, actor, json.dumps(details, ensure_ascii=False), created_at),
        )
        self.audit_file.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_file.open("a", encoding="utf-8") as output:
            output.write(
                json.dumps(
                    {
                        "import_id": import_id,
                        "event": event,
                        "actor": actor,
                        "details": details,
                        "created_at": created_at,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    def _serialize_import(self, row: sqlite3.Row) -> dict:
        return {
            "id": row["id"],
            "filename": row["filename"],
            "media_type": _guess_media_type(row["filename"], row["media_type"]),
            "file_url": (
                None
                if row["status"] == "rejected"
                else f"/datasets/imports/{row['id']}/file"
            ),
            "content_sha256": row["content_sha256"],
            "record_key": row["record_key"],
            "extracted": json.loads(row["extracted_json"]),
            "current": json.loads(row["current_json"]) if row["current_json"] else None,
            "changes": json.loads(row["changes_json"]),
            "status": row["status"],
            "created_at": row["created_at"],
            "reviewed_at": row["reviewed_at"],
            "reviewer": row["reviewer"],
            "review_reason": row["review_reason"],
        }

    def _resolve_upload_path(
        self,
        import_id: str,
        filename: str,
        stored_path: str | None,
        category: str | None = None,
    ) -> Path | None:
        root = self.upload_dir.resolve()
        candidates: list[Path] = []
        if stored_path:
            candidates.append(Path(stored_path))
        if category:
            candidates.append(
                self.upload_dir
                / _upload_category_slug(category)
                / import_id
                / filename
            )
        candidates.append(self.upload_dir / import_id / filename)
        candidates.extend(self.upload_dir.glob(f"*/{import_id}/{filename}"))
        if not _TIMESTAMPED_HASH_PATTERN.match(import_id) and len(import_id) >= 12:
            candidates.extend(
                self.upload_dir.glob(f"*/*{import_id[:12]}/{filename}")
            )
            candidates.extend(self.upload_dir.glob(f"*/*{import_id}/{filename}"))
        for candidate in candidates:
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if root in resolved.parents and resolved.is_file():
                return resolved
        return None

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _inside_dataset(self, path: Path) -> Path:
        resolved = path.resolve()
        root = self.dataset_dir.resolve()
        if resolved.parent == root or root in resolved.parents:
            return resolved
        raise ValueError("Stored dataset path is outside the dataset directory.")

    @staticmethod
    def _safe_filename(filename: str) -> str:
        candidate = unicodedata.normalize("NFC", Path(filename).name)
        cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", candidate)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
        return cleaned[:180] or "upload"


def diff_records(current: dict | None, proposed: dict) -> list[dict]:
    if current is None:
        return [
            {"field": field, "before": None, "after": value}
            for field, value in proposed.items()
            if value not in (None, "", [], {})
        ]

    differences = []
    for field in ("record_key", "title", "category", "effective_date", "summary"):
        if current.get(field) != proposed.get(field):
            differences.append(
                {
                    "field": field,
                    "before": current.get(field),
                    "after": proposed.get(field),
                }
            )
    current_sections = {
        section.get("heading"): section.get("content", "")
        for section in current.get("sections", [])
    }
    proposed_sections = {
        section.get("heading"): section.get("content", "")
        for section in proposed.get("sections", [])
    }
    for heading in sorted(current_sections.keys() | proposed_sections.keys()):
        if current_sections.get(heading) != proposed_sections.get(heading):
            differences.append(
                {
                    "field": f"sections.{heading}",
                    "before": current_sections.get(heading),
                    "after": proposed_sections.get(heading),
                }
            )
    if current.get("qa_pairs", []) != proposed.get("qa_pairs", []):
        differences.append(
            {
                "field": "qa_pairs",
                "before": current.get("qa_pairs", []),
                "after": proposed.get("qa_pairs", []),
            }
        )
    return differences


def render_dataset_document(document: dict) -> str:
    lines = [f"# {document['title']}"]
    lines.extend(
        [
            "",
            f"Record: {document['record_key']}",
            f"Category: {document['category']}",
        ]
    )
    if document.get("effective_date"):
        lines.append(f"Effective date: {document['effective_date']}")
    if document.get("summary"):
        lines.extend(["", "## Summary", document["summary"]])
    for section in document.get("sections", []):
        lines.extend(["", f"## {section['heading']}", section["content"]])
    if document.get("qa_pairs"):
        lines.extend(["", "## Questions and answers"])
        index = 0
        for pair in document["qa_pairs"]:
            question = (pair.get("question") or "").strip()
            if not question:
                continue
            index += 1
            lines.extend(["", f"Question {index}: {question}"])
            answer = (pair.get("answer") or "").strip()
            if answer:
                lines.extend(
                    line.strip() for line in answer.splitlines() if line.strip()
                )
    return "\n".join(lines).strip() + "\n"


def _safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", _fold_vietnamese(value)).strip("-").casefold()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def optimize_local_storage() -> dict:
    """Compact upload/chat storage and enable NTFS compression on record/ on Windows."""
    from src.api import chat_history

    upload_result = ManualUploadStore().compact_storage()
    chat_before, chat_after = chat_history.compact()
    ntfs_compressed = False
    record_dir = DATASET_DIR / "record"
    if os.name == "nt" and record_dir.exists():
        try:
            proc = subprocess.run(
                ["compact", "/c", f"/s:{record_dir}"],
                capture_output=True,
                text=True,
                check=False,
            )
            ntfs_compressed = proc.returncode == 0
        except OSError:
            ntfs_compressed = False
    return {
        "uploads": upload_result,
        "chat_db_bytes_before": chat_before,
        "chat_db_bytes_after": chat_after,
        "ntfs_compressed_record_dir": ntfs_compressed,
    }


if __name__ == "__main__":
    summary = optimize_local_storage()
    up = summary["uploads"]
    print(
        f"Uploads cleanup: removed {up['removed_files']} file(s), "
        f"reclaimed {up['reclaimed_upload_bytes'] / 1024:.1f} KB"
    )
    print(
        f"manual_uploads.sqlite3: {up['db_bytes_before'] / 1024:.1f} KB -> "
        f"{up['db_bytes_after'] / 1024:.1f} KB"
    )
    print(
        f"chat_history.sqlite3: {summary['chat_db_bytes_before'] / 1024:.1f} KB -> "
        f"{summary['chat_db_bytes_after'] / 1024:.1f} KB"
    )
    print(
        f"NTFS compression on data/dataset/record: "
        f"{'enabled' if summary['ntfs_compressed_record_dir'] else 'skipped'}"
    )
