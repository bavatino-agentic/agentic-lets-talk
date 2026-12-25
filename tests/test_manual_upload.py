import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.agent.ingestion.ocr import extract_dataset_document
from src.agent.ingestion.store import (
    ManualUploadStore,
    diff_records,
    parse_open_file_command,
    render_dataset_document,
)
from src.agent.ingestion.sql_tool import DatasetSqlTool
from src.agent.rag.documents import _sectioned_document
from src.agent.rag.pipeline import RAGPipeline, _extract_clarification_options


class ManualUploadOCRTests(unittest.TestCase):
    def test_text_extraction_uses_structured_output_and_selected_category(self):
        payload = {
            "record_key": "HR-42",
            "title": "Leave Policy",
            "category": "wrong-category",
            "effective_date": "2026-01-01",
            "summary": "Annual leave rules.",
            "sections": [
                {"heading": "Entitlement", "content": "Employees receive 20 days."}
            ],
            "qa_pairs": [
                {
                    "question": "How many leave days are available?",
                    "answer": "Twenty days.",
                }
            ],
        }
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload))
                )
            ]
        )
        gateway = Mock()
        gateway.complete.return_value = response

        document = extract_dataset_document(
            gateway,
            "leave-policy.txt",
            "text/plain",
            b"# Leave Policy\nEmployees receive 20 days.",
            "hr",
        )

        self.assertEqual(document.record_key, "HR-42")
        self.assertEqual(document.category, "hr")
        request = gateway.complete.call_args.kwargs
        self.assertEqual(
            request["response_format"]["json_schema"]["name"], "dataset_document"
        )
        self.assertIn("Leave Policy", request["messages"][1]["content"])
        self.assertIn("immutable source metadata", request["messages"][1]["content"])
        self.assertIn(
            "Preserve the uploaded filename exactly",
            request["messages"][0]["content"],
        )

    def test_simplified_extraction_structure_and_rendering(self):
        payload = {
            "record_key": "Great-horned Owls",
            "title": "GREAT-HORNED OWLS",
            "category": "dailywarmups-1",
            "effective_date": None,
            "summary": "A reading passage about great-horned owls.",
            "sections": [
                {
                    "heading": "GREAT-HORNED OWLS",
                    "content": "Have you ever heard a hoot as the sun goes down?",
                }
            ],
            "qa_pairs": [
                {
                    "question": "In this passage, the word swoop means . . .",
                    "answer": "a. run.\nb. fly.\nc. skip.\nd. skate.",
                }
            ],
        }
        gateway = Mock()
        gateway.complete.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))
            ]
        )

        document = extract_dataset_document(
            gateway,
            "Great-Horned Owls.pdf",
            "application/pdf",
            b"%PDF-1.4\n/Type /Page\n/Type /Page",
            "dailywarmups-1",
        )

        rendered = render_dataset_document(document.model_dump(mode="json"))
        prompt_text = gateway.complete.call_args.kwargs["messages"][1]["content"][0]["text"]
        self.assertIn("Extract ONLY the body content verbatim into coherent sections", prompt_text)
        self.assertIn("Do NOT include file/worksheet metadata, page headers, Name/Date blanks", prompt_text)
        self.assertIn("footers", prompt_text)
        self.assertIn('Put ONLY the clean question text in "question"', prompt_text)
        self.assertIn('each choice on its own line', prompt_text)
        self.assertEqual(
            rendered,
            "# GREAT-HORNED OWLS\n\n"
            "Record: Great-horned Owls\n"
            "Category: dailywarmups-1\n\n"
            "## Summary\n"
            "A reading passage about great-horned owls.\n\n"
            "## GREAT-HORNED OWLS\n"
            "Have you ever heard a hoot as the sun goes down?\n\n"
            "## Questions and answers\n\n"
            "Question 1: In this passage, the word swoop means . . .\n"
            "a. run.\n"
            "b. fly.\n"
            "c. skip.\n"
            "d. skate.\n",
        )

    def test_image_extraction_sends_inline_vision_payload(self):
        payload = {
            "record_key": "IMG-1",
            "title": "Scanned policy",
            "category": "hr",
            "effective_date": None,
            "summary": "",
            "sections": [{"heading": "Policy", "content": "Do not share secrets."}],
            "qa_pairs": [],
        }
        gateway = Mock()
        gateway.complete.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))
            ]
        )

        extract_dataset_document(
            gateway, "scan.png", "image/png", b"\x89PNG", "hr"
        )

        content = gateway.complete.call_args.kwargs["messages"][1]["content"]
        self.assertEqual(content[1]["type"], "image_url")
        self.assertTrue(
            content[1]["image_url"]["url"].startswith("data:image/png;base64,")
        )

    def test_extraction_normalizes_null_fields_empty_headings_and_open_ended_qa(self):
        payload = {
            "record_key": "  ",
            "title": "Worksheet Title",
            "category": None,
            "effective_date": "",
            "summary": None,
            "sections": [{"heading": "", "content": "Body text."}],
            "qa_pairs": [{"question": "Write your thoughts.", "answer": ""}],
        }
        gateway = Mock()
        gateway.complete.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=json.dumps(payload)),
                )
            ]
        )

        document = extract_dataset_document(
            gateway, "051 - The Food Chain.pdf", "application/pdf", b"%PDF-1.4", "reading"
        )

        self.assertEqual(document.record_key, "051 - The Food Chain")
        self.assertEqual(document.title, "Worksheet Title")
        self.assertEqual(document.category, "reading")
        self.assertIsNone(document.effective_date)
        self.assertEqual(document.summary, "")
        self.assertEqual(document.sections[0].heading, "Worksheet Title")
        self.assertEqual(document.sections[0].content, "Body text.")
        self.assertEqual(document.qa_pairs[0].question, "Write your thoughts.")
        self.assertEqual(document.qa_pairs[0].answer, "")

        rendered = render_dataset_document(document.model_dump(mode="json"))
        self.assertTrue(rendered.endswith("Question 1: Write your thoughts.\n"))
        self.assertNotIn("Answer:", rendered)

    def test_extraction_retries_with_json_object_fallback_after_invalid_first_attempt(self):
        valid_payload = {
            "record_key": "017 - Millipedes",
            "title": "MILLIPEDES",
            "category": "dailywarmups-1",
            "effective_date": None,
            "summary": "Facts about millipedes.",
            "sections": [{"heading": "MILLIPEDES", "content": "Millipedes have many legs."}],
            "qa_pairs": [],
        }
        gateway = Mock()
        gateway.complete.side_effect = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="length",
                        message=SimpleNamespace(content='{"record_key": "017'),
                    )
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content=json.dumps(valid_payload)),
                    )
                ]
            ),
        ]

        document = extract_dataset_document(
            gateway, "017 - Millipedes.pdf", "application/pdf", b"%PDF-1.4", "dailywarmups-1"
        )

        self.assertEqual(gateway.complete.call_count, 2)
        first_call = gateway.complete.call_args_list[0].kwargs
        second_call = gateway.complete.call_args_list[1].kwargs
        self.assertEqual(first_call["response_format"]["type"], "json_schema")
        self.assertEqual(second_call["response_format"], {"type": "json_object"})
        self.assertEqual(second_call["max_tokens"], 16000)
        self.assertEqual(second_call["temperature"], 0.1)
        self.assertEqual(document.title, "MILLIPEDES")

    def test_extraction_reports_clear_error_for_blank_page(self):
        blank_payload = {
            "record_key": "089 - Blank (Page 88)",
            "title": "Blank",
            "category": "dailywarmups-1",
            "effective_date": None,
            "summary": "",
            "sections": [],
            "qa_pairs": [],
        }
        gateway = Mock()
        gateway.complete.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=json.dumps(blank_payload)),
                )
            ]
        )

        with self.assertRaisesRegex(
            ValueError, "No extractable content found in this document."
        ):
            extract_dataset_document(
                gateway,
                "089 - Blank (Page 88).pdf",
                "application/pdf",
                b"%PDF-1.4",
                "dailywarmups-1",
            )

    def test_extraction_tolerates_raw_control_chars_and_trailing_commas(self):
        from src.agent.gateway.client import parse_json_object

        raw_output = (
            '{\n'
            '  "record_key": "059 - Bison",\n'
            '  "title": "BISON",\n'
            '  "sections": [{"heading": "BISON", "content": "Line 1\nLine 2",},],\n'
            '  "qa_pairs": [],\n'
            '}'
        )
        parsed = parse_json_object(raw_output)
        self.assertEqual(parsed["record_key"], "059 - Bison")
        self.assertEqual(parsed["sections"][0]["content"], "Line 1\nLine 2")

        wrapped = parse_json_object('[{"record_key": "070 - Germs"}]')
        self.assertEqual(wrapped["record_key"], "070 - Germs")

        with self.assertRaises(ValueError):
            parse_json_object("[1, 2, 3]")

    def test_extraction_prompt_loaded_from_prompts_folder(self):
        from src.agent.rag.prompts import (
            _base_extraction_prompt_path,
            load_extraction_prompt,
        )
        from src.agent.settings import PROMPTS_DIR

        self.assertEqual(
            _base_extraction_prompt_path(), PROMPTS_DIR / "extraction.txt"
        )
        system, user_template, retry = load_extraction_prompt()
        self.assertTrue(system)
        self.assertIn("{category}", user_template)
        self.assertTrue(retry)

        valid_payload = {
            "record_key": "DOC-1",
            "title": "Sample",
            "category": "hr",
            "effective_date": None,
            "summary": "",
            "sections": [{"heading": "Body", "content": "Hello."}],
            "qa_pairs": [],
        }
        gateway = Mock()
        gateway.complete.side_effect = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content="not json"),
                    )
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content=json.dumps(valid_payload)),
                    )
                ]
            ),
        ]

        with patch(
            "src.agent.ingestion.ocr.load_extraction_prompt",
            return_value=("CUSTOM SYS", "CUSTOM USER {category}", "CUSTOM RETRY"),
        ):
            extract_dataset_document(
                gateway, "sample.txt", "text/plain", b"Hello.", "hr"
            )

        first_messages = gateway.complete.call_args_list[0].kwargs["messages"]
        second_messages = gateway.complete.call_args_list[1].kwargs["messages"]
        self.assertEqual(first_messages[0]["content"], "CUSTOM SYS")
        self.assertIn("CUSTOM USER 'hr'", first_messages[1]["content"])
        self.assertIn("CUSTOM RETRY", second_messages[1]["content"])

    def test_category_prompt_learns_from_approved_records_and_preserves_custom_notes(self):
        from src.agent.ingestion.ocr import ExtractedDatasetDocument
        from src.agent.rag.prompts import (
            _LEARNED_END,
            _LEARNED_START,
            load_extraction_prompt,
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prompts_dir = root / "prompts"
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
                prompts_dir=prompts_dir,
            )
            doc1 = ExtractedDatasetDocument.model_validate(
                {
                    "record_key": "DOCUMENT 01",
                    "title": "Alpha Profile",
                    "category": "acme-group",
                    "effective_date": "2025-05-01",
                    "summary": "Overview of Acme Group operations.",
                    "sections": [
                        {"heading": "1. Overview", "content": "Acme details."},
                        {"heading": "2. Strategy", "content": "Acme strategy."},
                    ],
                    "qa_pairs": [],
                }
            )
            imp1 = store.create_import("alpha.pdf", b"%PDF-1.4 a", doc1)
            store.review(imp1["id"], "approve", "reviewer-1")

            cat_prompt_path = prompts_dir / "cooking" / "acme-group.txt"
            self.assertTrue(cat_prompt_path.is_file())
            system, user_tpl, retry = load_extraction_prompt(
                category="acme-group", prompts_dir=prompts_dir
            )
            self.assertTrue(system)
            self.assertIn('learned from 1 approved "acme-group" record(s)', user_tpl)
            self.assertIn("DOCUMENT 01", user_tpl)
            self.assertIn("YYYY-MM-DD", user_tpl)
            self.assertIn("qa_pairs: Keep as []", user_tpl)
            self.assertTrue(retry)

            # Simulate a manual note outside the learned markers
            raw = cat_prompt_path.read_text(encoding="utf-8")
            raw = raw.replace(
                "[SYSTEM]\n", "[SYSTEM]\nCustom note: preserve me.\n", 1
            )
            cat_prompt_path.write_text(raw, encoding="utf-8")

            # Approve a second record (with updated heading & matching prefix)
            doc2 = ExtractedDatasetDocument.model_validate(
                {
                    "record_key": "DOCUMENT 02",
                    "title": "Acme Mandate",
                    "category": "acme-group",
                    "effective_date": "2025-05-16",
                    "summary": "Executive mandate for Acme expansion.",
                    "sections": [
                        {"heading": "1. Overview", "content": "Mandate body."},
                        {"heading": "2. Mandate", "content": "Evaluation scope."},
                    ],
                    "qa_pairs": [],
                }
            )
            imp2 = store.create_import("beta.pdf", b"%PDF-1.4 b", doc2)
            store.review(imp2["id"], "approve", "reviewer-1")

            updated_raw = cat_prompt_path.read_text(encoding="utf-8")
            self.assertEqual(updated_raw.count(_LEARNED_START), 1)
            self.assertEqual(updated_raw.count(_LEARNED_END), 1)
            self.assertIn("Custom note: preserve me.", updated_raw)
            self.assertIn('learned from 2 approved "acme-group" record(s)', updated_raw)
            self.assertIn('"DOCUMENT <number>"', updated_raw)
            self.assertIn("DOCUMENT 02", updated_raw)
            self.assertIn("preserve numbered section headings", updated_raw)

            # Fallback for unknown category uses base cooking prompt
            _, fallback_user, _ = load_extraction_prompt(
                category="no-such-category", prompts_dir=prompts_dir
            )
            self.assertNotIn("LEARNED_CATEGORY_GUIDANCE", fallback_user)

            # extract_dataset_document passes category into load_extraction_prompt
            gateway = Mock()
            gateway.complete.return_value = SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content=json.dumps(
                                {
                                    "record_key": "DOCUMENT 03",
                                    "title": "Third",
                                    "category": "acme-group",
                                    "effective_date": "2025-06-01",
                                    "summary": "Summary.",
                                    "sections": [
                                        {"heading": "1. Overview", "content": "Body."}
                                    ],
                                    "qa_pairs": [],
                                }
                            )
                        ),
                    )
                ]
            )
            with patch(
                "src.agent.ingestion.ocr.load_extraction_prompt",
                wraps=lambda **kw: load_extraction_prompt(
                    prompts_dir=prompts_dir, **kw
                ),
            ):
                extract_dataset_document(
                    gateway,
                    "gamma.txt",
                    "text/plain",
                    b"Gamma body.",
                    "acme-group",
                )
            sent_messages = gateway.complete.call_args.kwargs["messages"]
            self.assertIn("Custom note: preserve me.", sent_messages[0]["content"])
            self.assertIn('"DOCUMENT <number>"', sent_messages[1]["content"])


class ManualUploadStoreTests(unittest.TestCase):
    def test_review_matches_record_reports_field_changes_and_promotes_document(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            original = self._document("Employees receive 20 days.")
            first = store.create_import(
                "leave-policy.png", b"first-file", original
            )
            approved = store.review(
                first["id"], "approve", "HR-001", "Verified against policy"
            )
            self.assertEqual(approved["status"], "approved")
            self.assertIn(
                "20 days",
                (
                    root / "dataset" / "record" / "hr" / "leave-policy.txt"
                ).read_text(encoding="utf-8"),
            )

            changed = self._document("Employees receive 25 days.")
            second = store.create_import("leave-policy-v2.png", b"second-file", changed)

            self.assertTrue(
                any(
                    change["field"] == "sections.Entitlement"
                    and change["before"] == "Employees receive 20 days."
                    and change["after"] == "Employees receive 25 days."
                    for change in second["changes"]
                )
            )
            updated = store.review(second["id"], "approve", "HR-002")
            self.assertEqual(updated["status"], "approved")
            promoted = list((root / "dataset" / "record" / "hr").glob("*.txt"))
            self.assertEqual(len(promoted), 1)
            self.assertEqual(promoted[0].name, "leave-policy-v2.txt")
            self.assertIn("25 days", promoted[0].read_text(encoding="utf-8"))
            self.assertEqual(store.metrics()["approved_records"], 1)
            self.assertEqual(len(store.list_audit_events()), 4)
            self.assertTrue((root / "audit.jsonl").exists())

            repeated = store.review(first["id"], "approve", "HR-003")
            self.assertEqual(repeated["status"], "approved")
            self.assertEqual(len(store.list_audit_events()), 4)

    def test_review_rejects_dataset_filename_collision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            first = store.create_import(
                "policy.pdf", b"first-file", self._document("First policy.")
            )
            store.review(first["id"], "approve", "HR-001")

            second_document = self._document("Second policy.")
            second_document.record_key = "HR-43"
            second = store.create_import("policy.png", b"second-file", second_document)

            with self.assertRaisesRegex(ValueError, "Dataset filename already exists"):
                store.review(second["id"], "approve", "HR-002")

            self.assertIn(
                "First policy.",
                (root / "dataset" / "record" / "hr" / "policy.txt").read_text(
                    encoding="utf-8"
                ),
            )

    def test_initialize_migrates_legacy_approved_filename(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = (
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            store = ManualUploadStore(*paths)
            staged = store.create_import(
                "Company Profile.pdf",
                b"company-profile",
                self._document("Company profile."),
            )
            store.review(staged["id"], "approve", "HR-001")

            legacy_path = root / "dataset" / "hr" / "hr-42-legacy123.txt"
            legacy_path.parent.mkdir(parents=True)
            os.replace(
                root / "dataset" / "record" / "hr" / "Company Profile.txt",
                legacy_path,
            )
            connection = sqlite3.connect(paths[0])
            try:
                connection.execute(
                    """
                    UPDATE approved_dataset_records
                    SET output_path = ?
                    WHERE record_key = ?
                    """,
                    (str(legacy_path), "HR-42"),
                )
                connection.commit()
            finally:
                connection.close()

            ManualUploadStore(*paths)

            migrated_path = (
                root / "dataset" / "record" / "hr" / "Company Profile.txt"
            )
            self.assertTrue(migrated_path.exists())
            self.assertFalse(legacy_path.exists())
            connection = sqlite3.connect(paths[0])
            try:
                stored_path = connection.execute(
                    "SELECT output_path FROM approved_dataset_records "
                    "WHERE record_key = ?",
                    ("HR-42",),
                ).fetchone()[0]
            finally:
                connection.close()
            self.assertEqual(stored_path, str(migrated_path))

            connection = sqlite3.connect(paths[0])
            try:
                missing_path = root / "dataset" / "hr" / "missing.txt"
                connection.execute(
                    """
                    UPDATE approved_dataset_records
                    SET output_path = ?
                    WHERE record_key = ?
                    """,
                    (str(missing_path), "HR-42"),
                )
                connection.commit()
            finally:
                connection.close()

            ManualUploadStore(*paths)
            connection = sqlite3.connect(paths[0])
            try:
                repaired_path = connection.execute(
                    "SELECT output_path FROM approved_dataset_records "
                    "WHERE record_key = ?",
                    ("HR-42",),
                ).fetchone()[0]
            finally:
                connection.close()
            self.assertEqual(repaired_path, str(migrated_path))

            stale_project_path = root.parent / "old-project" / "data" / "dataset" / "upload" / "hr" / "Company Profile.txt"
            connection = sqlite3.connect(paths[0])
            try:
                connection.execute(
                    """
                    UPDATE approved_dataset_records
                    SET output_path = ?
                    WHERE record_key = ?
                    """,
                    (str(stale_project_path), "HR-42"),
                )
                connection.commit()
            finally:
                connection.close()

            ManualUploadStore(*paths)
            connection = sqlite3.connect(paths[0])
            try:
                repaired_path = connection.execute(
                    "SELECT output_path FROM approved_dataset_records "
                    "WHERE record_key = ?",
                    ("HR-42",),
                ).fetchone()[0]
            finally:
                connection.close()
            self.assertEqual(repaired_path, str(migrated_path))

    def test_sql_tool_only_answers_allowlisted_operational_questions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            store.create_import(
                "pending.txt", b"pending", self._document("Pending policy")
            )
            tool = DatasetSqlTool(root / "uploads.sqlite3")

            result = tool.answer("How many pending dataset uploads are there?")

            self.assertEqual(result["confidence"], 1.0)
            self.assertIn("1 pending dataset uploads", result["answer"])
            self.assertIsNone(tool.answer("SELECT * FROM dataset_imports"))

    def test_section_diff_marks_added_and_removed_fields(self):
        current = {
            "sections": [
                {"heading": "Old", "content": "old"},
                {"heading": "Same", "content": "same"},
            ],
            "qa_pairs": [],
        }
        proposed = {
            "sections": [
                {"heading": "New", "content": "new"},
                {"heading": "Same", "content": "same"},
            ],
            "qa_pairs": [],
        }

        fields = {change["field"] for change in diff_records(current, proposed)}

        self.assertEqual(fields, {"sections.New", "sections.Old"})

    def test_review_cleans_up_rejected_and_superseded_upload_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            rejected = store.create_import(
                "rejected.pdf",
                b"%PDF-1.4 reject me",
                self._document("Rejected version."),
            )
            rejected_dir = root / "uploads" / "hr" / rejected["id"]
            self.assertTrue(rejected_dir.is_dir())
            store.review(rejected["id"], "reject", "reviewer-1", "Outdated")
            self.assertFalse(rejected_dir.exists())
            rejected_record = store.get_import(rejected["id"])
            self.assertEqual(rejected_record["status"], "rejected")
            self.assertIsNone(rejected_record["file_url"])
            self.assertIsNone(store.get_import_file(rejected["id"]))
            conn = sqlite3.connect(root / "uploads.sqlite3")
            try:
                orig_path = conn.execute(
                    "SELECT original_path FROM dataset_imports WHERE id = ?",
                    (rejected["id"],),
                ).fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(orig_path, "")
            self.assertTrue(
                any(
                    ev["event"] == "rejected" and ev["import_id"] == rejected["id"]
                    for ev in store.list_audit_events()
                )
            )

            first = store.create_import(
                "policy-v1.pdf",
                b"%PDF-1.4 v1",
                self._document("Version 1."),
            )
            store.review(first["id"], "approve", "reviewer-1")
            first_dir = root / "uploads" / "hr" / first["id"]
            self.assertTrue(first_dir.is_dir())

            second = store.create_import(
                "policy-v2.pdf",
                b"%PDF-1.4 v2",
                self._document("Version 2."),
            )
            store.review(second["id"], "approve", "reviewer-1")
            self.assertFalse(first_dir.exists())
            self.assertIsNotNone(store.get_import_file(second["id"]))

    def test_compact_storage_removes_orphans_and_vacuums_database(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            approved = store.create_import(
                "approved.pdf",
                b"%PDF-1.4 approved",
                self._document("Approved body."),
            )
            store.review(approved["id"], "approve", "reviewer-1")
            pending = store.create_import(
                "pending.pdf",
                b"%PDF-1.4 pending",
                self._document("Pending body."),
            )

            orphan_dir = root / "uploads" / "orphan-dir"
            orphan_dir.mkdir(parents=True)
            (orphan_dir / "old.pdf").write_bytes(b"x" * 2048)
            stray_file = root / "uploads" / "manual_uploads.sqlite3"
            stray_file.write_bytes(b"stray")

            result = store.compact_storage()
            self.assertEqual(result["removed_files"], 2)
            self.assertGreaterEqual(result["reclaimed_upload_bytes"], 2048 + 5)
            self.assertFalse(orphan_dir.exists())
            self.assertFalse(stray_file.exists())
            self.assertIsNotNone(store.get_import_file(approved["id"]))
            self.assertIsNotNone(store.get_import_file(pending["id"]))
            self.assertGreater(result["db_bytes_after"], 0)

    def test_uploads_grouped_by_category_with_timestamp_prefixed_hash(self):
        import re
        from src.agent.ingestion.ocr import ExtractedDatasetDocument

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            hr_doc = ExtractedDatasetDocument.model_validate(
                {
                    "record_key": "HR-100",
                    "title": "HR Guide",
                    "category": "HR Policies",
                    "sections": [{"heading": "Overview", "content": "HR content."}],
                    "qa_pairs": [],
                }
            )
            fin_doc = ExtractedDatasetDocument.model_validate(
                {
                    "record_key": "FIN-100",
                    "title": "Finance Report",
                    "category": "Finance",
                    "sections": [{"heading": "Overview", "content": "Finance content."}],
                    "qa_pairs": [],
                }
            )
            hr_import = store.create_import("hr_guide.pdf", b"%PDF hr", hr_doc)
            fin_import = store.create_import("fin_report.pdf", b"%PDF fin", fin_doc)

            id_pattern = re.compile(r"^\d{14}[0-9a-f]{12}$")
            self.assertRegex(hr_import["id"], id_pattern)
            self.assertRegex(fin_import["id"], id_pattern)

            hr_path = root / "uploads" / "hr-policies" / hr_import["id"] / "hr_guide.pdf"
            fin_path = root / "uploads" / "finance" / fin_import["id"] / "fin_report.pdf"
            self.assertTrue(hr_path.is_file())
            self.assertTrue(fin_path.is_file())

            moved_doc = hr_doc.model_copy(update={"category": "Legal"})
            store.update_extracted(hr_import["id"], moved_doc, editor="reviewer")
            new_hr_path = root / "uploads" / "legal" / hr_import["id"] / "hr_guide.pdf"
            self.assertTrue(new_hr_path.is_file())
            self.assertFalse(hr_path.exists())
            self.assertFalse((root / "uploads" / "hr-policies").exists())
            file_info = store.get_import_file(hr_import["id"])
            self.assertEqual(Path(file_info["original_path"]).resolve(), new_hr_path.resolve())

    def test_initialize_migrates_legacy_flat_uploads_into_category_and_timestamp_prefix(self):
        import json

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = (
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            ManualUploadStore(*paths)

            legacy_id = "abcdef0123456789abcdef0123456789"
            created_at = "2026-12-20T08:15:30+00:00"
            legacy_dir = root / "uploads" / legacy_id
            legacy_dir.mkdir(parents=True)
            legacy_file = legacy_dir / "sample.pdf"
            legacy_file.write_bytes(b"%PDF-1.4 legacy")

            output_dir = root / "dataset" / "record" / "finance-group"
            output_dir.mkdir(parents=True)
            output_file = output_dir / "sample.txt"
            output_file.write_text("# Sample\n", encoding="utf-8")

            doc_json = json.dumps(
                {
                    "record_key": "FIN-1",
                    "title": "Sample Finance",
                    "category": "Finance Group",
                    "sections": [{"heading": "Summary", "content": "Legacy body."}],
                    "qa_pairs": [],
                }
            )
            conn = sqlite3.connect(paths[0])
            try:
                conn.execute(
                    """
                    INSERT INTO dataset_imports (
                        id, filename, original_path, media_type, content_sha256,
                        record_key, extracted_json, current_json, changes_json,
                        status, created_at, reviewed_at, reviewer, review_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, '[]', 'approved', ?, ?, 'reviewer', '')
                    """,
                    (
                        legacy_id,
                        "sample.pdf",
                        str(legacy_file),
                        "application/pdf",
                        "deadbeef",
                        "FIN-1",
                        doc_json,
                        created_at,
                        created_at,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO approved_dataset_records (
                        record_key, document_json, output_path, import_id,
                        source_filename, original_path, media_type,
                        approved_at, approved_by
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "FIN-1",
                        doc_json,
                        str(output_file),
                        legacy_id,
                        "sample.pdf",
                        str(legacy_file),
                        "application/pdf",
                        created_at,
                        "reviewer",
                    ),
                )
                conn.commit()
            finally:
                conn.close()

            migrated_store = ManualUploadStore(*paths)
            expected_path = (
                root
                / "uploads"
                / "finance-group"
                / "20261220081530abcdef012345"
                / "sample.pdf"
            )
            self.assertFalse(legacy_dir.exists())
            self.assertTrue(expected_path.is_file())

            conn = sqlite3.connect(paths[0])
            try:
                import_orig = conn.execute(
                    "SELECT original_path FROM dataset_imports WHERE id = ?",
                    (legacy_id,),
                ).fetchone()[0]
                approved_orig = conn.execute(
                    "SELECT original_path FROM approved_dataset_records WHERE import_id = ?",
                    (legacy_id,),
                ).fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(import_orig, str(expected_path))
            self.assertEqual(approved_orig, str(expected_path))

            file_info = migrated_store.get_import_file(legacy_id)
            self.assertIsNotNone(file_info)
            self.assertEqual(
                Path(file_info["original_path"]).resolve(), expected_path.resolve()
            )

            orphan_dir = root / "uploads" / "orphan"
            orphan_dir.mkdir(parents=True)
            (orphan_dir / "junk.pdf").write_bytes(b"junk")
            compact_result = migrated_store.compact_storage()
            self.assertEqual(compact_result["removed_files"], 1)
            self.assertFalse(orphan_dir.exists())
            self.assertTrue(expected_path.is_file())

            # Leftover empty <timestamp><hash> folders are pruned on initialization
            stale_empty = root / "uploads" / "finance-group" / "20261220080000deadbeef1234"
            stale_empty.mkdir(parents=True)
            restarted_store = ManualUploadStore(*paths)
            self.assertFalse(stale_empty.exists())
            self.assertTrue(expected_path.is_file())

            # Superseding an approved record removes both old file and its <timestamp><hash> folder
            replacement = restarted_store.create_import(
                "sample-v2.pdf",
                b"%PDF-1.4 v2",
                self._document("Updated body.").model_copy(
                    update={"record_key": "FIN-1", "category": "Finance Group"}
                ),
            )
            replacement_dir = Path(restarted_store.get_import_file(replacement["id"])["original_path"]).parent
            self.assertTrue(replacement_dir.is_dir())
            restarted_store.review(replacement["id"], "approve", "reviewer-2")
            self.assertFalse(expected_path.exists())
            self.assertFalse(expected_path.parent.exists())
            self.assertTrue(replacement_dir.is_dir())

    @staticmethod
    def _document(content):
        from src.agent.ingestion.ocr import ExtractedDatasetDocument

        return ExtractedDatasetDocument.model_validate(
            {
                "record_key": "HR-42",
                "title": "Leave Policy",
                "category": "hr",
                "effective_date": "2026-01-01",
                "summary": "Annual leave rules.",
                "sections": [
                    {"heading": "Entitlement", "content": content}
                ],
                "qa_pairs": [],
            }
        )


class SectionAwareChunkTests(unittest.TestCase):
    def test_markdown_headings_are_preserved_as_section_boundaries(self):
        sections = _sectioned_document(
            "# Leave Policy\nRecord: HR-42\n## Entitlement\nTwenty days.\n"
            "## Carryover\nFive days maximum."
        )

        self.assertEqual(
            sections,
            [
                ("Leave Policy", "Leave Policy\nRecord: HR-42"),
                ("Entitlement", "Entitlement\nTwenty days."),
                ("Carryover", "Carryover\nFive days maximum."),
            ],
        )


class UploadReviewQueueTests(unittest.TestCase):
    @staticmethod
    def _sample_imports():
        return [
            {
                "id": "imp-1",
                "created_at": "2026-12-22T10:00:00Z",
                "extracted": {
                    "title": "Older Policy",
                    "category": "hr",
                    "summary": "Old summary.",
                    "sections": [],
                },
            },
            {
                "id": "imp-2",
                "created_at": "2026-12-22T11:00:00Z",
                "extracted": {
                    "title": "Latest Policy",
                    "category": "hr",
                    "summary": "Latest summary.",
                    "sections": [],
                },
            },
        ]

    @staticmethod
    def _run_review_app():
        from src.frontend.components.upload import render_upload_popup

        render_upload_popup()

    def _assert_clears_extracted_record(self, button_label: str):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(self._run_review_app)
        app.session_state["pending_dataset_imports"] = [self._sample_imports()[1]]
        app.session_state["chat_upload_results"] = [{"filename": "latest.txt", "changes": []}]
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ):
            app.run()

        self.assertTrue(
            any(exp.label == "Extracted record" for exp in app.expander)
        )
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ):
            app.text_area(key="dataset_review_reason").input("Looks good").run()

        ok_response = SimpleNamespace(ok=True, json=lambda: {})
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ), patch(
            "src.frontend.components.upload.requests.post", return_value=ok_response
        ) as post:
            next(btn for btn in app.button if btn.label == button_label).click().run()

        post.assert_called_once()
        self.assertEqual(app.session_state["pending_dataset_imports"], [])
        self.assertEqual(app.session_state["chat_upload_results"], [])
        self.assertNotIn("extracted_record_imp-2", app.session_state)
        self.assertNotIn("dataset_review_reason", app.session_state)
        self.assertEqual(len(app.expander), 0)
        self.assertEqual(
            [btn.label for btn in app.button if btn.label in {"Approve", "Reject"}],
            [],
        )
        self.assertTrue(
            any("No pending integrations." in cap.value for cap in app.caption)
        )

    def test_approve_clears_extracted_record_section(self):
        self._assert_clears_extracted_record("Approve")

    def test_reject_clears_extracted_record_section(self):
        self._assert_clears_extracted_record("Reject")

    def test_reject_single_pending_import_removes_correlative_upload_result(self):
        from streamlit.testing.v1 import AppTest

        imports = [
            {**self._sample_imports()[0], "filename": "older.pdf"},
            {**self._sample_imports()[1], "filename": "latest.pdf"},
        ]
        app = AppTest.from_function(self._run_review_app)
        app.session_state["pending_dataset_imports"] = imports
        app.session_state["chat_upload_results"] = [
            {"import_id": "imp-1", "filename": "older.pdf", "changes": []},
            {"import_id": "imp-2", "filename": "latest.pdf", "changes": []},
        ]
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ):
            app.run()

        ok_response = SimpleNamespace(ok=True, json=lambda: {})
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ), patch(
            "src.frontend.components.upload.requests.post", return_value=ok_response
        ) as post:
            next(
                btn for btn in app.button if btn.key == "reject_import_imp-2"
            ).click().run()

        post.assert_called_once()
        self.assertEqual(
            [item["id"] for item in app.session_state["pending_dataset_imports"]],
            ["imp-1"],
        )
        self.assertEqual(
            app.session_state["chat_upload_results"],
            [{"import_id": "imp-1", "filename": "older.pdf", "changes": []}],
        )
        self.assertTrue(
            any(
                "Record rejected and uploaded file removed." in msg.value
                for msg in app.success
            )
        )

    def test_multi_pending_imports_review_single_keeps_remaining(self):
        from streamlit.testing.v1 import AppTest

        imports = [
            {**self._sample_imports()[0], "filename": "older.pdf"},
            {**self._sample_imports()[1], "filename": "latest.pdf"},
        ]
        app = AppTest.from_function(self._run_review_app)
        app.session_state["pending_dataset_imports"] = imports
        app.session_state["chat_upload_results"] = [
            {"filename": "older.pdf", "changes": []},
            {"filename": "latest.pdf", "changes": []},
        ]
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ):
            app.run()

        self.assertEqual(
            [exp.label for exp in app.expander],
            [
                "Extracted record — latest.pdf",
                "Extracted record — older.pdf",
            ],
        )
        self.assertTrue(
            any(btn.label == "Approve all (2)" for btn in app.button)
        )
        self.assertTrue(
            any(btn.label == "Reject all (2)" for btn in app.button)
        )

        ok_response = SimpleNamespace(ok=True, json=lambda: {})
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ), patch(
            "src.frontend.components.upload.requests.post", return_value=ok_response
        ) as post:
            next(
                btn for btn in app.button if btn.key == "approve_import_imp-2"
            ).click().run()

        post.assert_called_once()
        self.assertEqual(
            [item["id"] for item in app.session_state["pending_dataset_imports"]],
            ["imp-1"],
        )
        self.assertEqual(len(app.expander), 1)
        self.assertEqual(app.expander[0].label, "Extracted record")
        self.assertEqual(len(app.session_state["chat_upload_results"]), 2)

    def test_multi_pending_imports_batch_approve_and_reject(self):
        from streamlit.testing.v1 import AppTest

        for button_key, decision in (
            ("approve_all_imports", "approve"),
            ("reject_all_imports", "reject"),
        ):
            with self.subTest(decision=decision):
                app = AppTest.from_function(self._run_review_app)
                app.session_state["pending_dataset_imports"] = self._sample_imports()
                app.session_state["chat_upload_results"] = [
                    {"filename": "older.pdf", "changes": []},
                    {"filename": "latest.pdf", "changes": []},
                ]
                with patch(
                    "src.frontend.components.upload._load_existing_categories",
                    return_value=["hr"],
                ):
                    app.run()

                batch_response = SimpleNamespace(
                    ok=True,
                    json=lambda: {
                        "decision": decision,
                        "total": 2,
                        "succeeded": 2,
                        "failed": 0,
                        "results": [
                            {"import_id": "imp-2", "ok": True},
                            {"import_id": "imp-1", "ok": True},
                        ],
                        "warning": None,
                    },
                )
                with patch(
                    "src.frontend.components.upload._load_existing_categories",
                    return_value=["hr"],
                ), patch(
                    "src.frontend.components.upload.requests.post",
                    return_value=batch_response,
                ) as post:
                    next(
                        btn for btn in app.button if btn.key == button_key
                    ).click().run()

                post.assert_called_once()
                self.assertTrue(
                    post.call_args.args[0].endswith("/datasets/imports/review-batch")
                )
                self.assertEqual(
                    post.call_args.kwargs["json"]["import_ids"],
                    ["imp-2", "imp-1"],
                )
                self.assertEqual(
                    post.call_args.kwargs["json"]["decision"], decision
                )
                self.assertEqual(app.session_state["pending_dataset_imports"], [])
                self.assertEqual(app.session_state["chat_upload_results"], [])
                self.assertEqual(len(app.expander), 0)

    def test_extract_uploaded_files_handles_multi_file_partial_failure(self):
        from src.frontend.components import upload as upload_mod

        fake_files = [
            SimpleNamespace(
                name="one.txt",
                type="text/plain",
                getvalue=lambda: b"first file",
            ),
            SimpleNamespace(
                name="two.txt",
                type="text/plain",
                getvalue=lambda: b"second file",
            ),
            SimpleNamespace(
                name="three.txt",
                type="text/plain",
                getvalue=lambda: b"third file",
            ),
        ]
        responses = [
            SimpleNamespace(
                ok=True,
                json=lambda: {"record_key": "REC-1", "changes": [{"field": "title"}]},
            ),
            SimpleNamespace(
                ok=False,
                json=lambda: {"detail": "Extraction failed"},
            ),
            SimpleNamespace(
                ok=True,
                json=lambda: {"record_key": "REC-3", "changes": []},
            ),
        ]
        class _AttrDict(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__

        fake_session_state = _AttrDict({"upload_file_nonce": 2})
        fake_status_slot = Mock()
        fake_status_slot.container.return_value.__enter__ = Mock(return_value=None)
        fake_status_slot.container.return_value.__exit__ = Mock(return_value=False)
        fake_progress = Mock()
        fake_status_text = Mock()

        with patch.object(upload_mod.st, "session_state", fake_session_state), patch.object(
            upload_mod.st, "progress", return_value=fake_progress
        ) as progress_mock, patch.object(
            upload_mod.st, "empty", return_value=fake_status_text
        ), patch.object(
            upload_mod.requests, "post", side_effect=responses
        ) as post, patch.object(
            upload_mod, "_load_pending_imports"
        ) as load_pending, patch.object(
            upload_mod._load_existing_categories, "clear"
        ) as clear_categories:
            results = upload_mod._extract_uploaded_files(
                fake_files, "hr", fake_status_slot
            )

        self.assertEqual(post.call_count, 3)
        self.assertEqual(
            results,
            [
                {
                    "filename": "one.txt",
                    "record_key": "REC-1",
                    "changes": [{"field": "title"}],
                },
                {
                    "filename": "two.txt",
                    "error": "Extraction failed",
                },
                {
                    "filename": "three.txt",
                    "record_key": "REC-3",
                    "changes": [],
                },
            ],
        )
        self.assertEqual(fake_session_state["chat_upload_results"], results)
        self.assertEqual(fake_session_state["latest_upload_category"], "hr")
        self.assertEqual(fake_session_state["upload_file_nonce"], 3)
        load_pending.assert_called_once()
        clear_categories.assert_called_once()
        progress_mock.assert_not_called()
        rendered_html = [
            call.args[0] for call in fake_status_text.markdown.call_args_list
        ]
        self.assertTrue(any("upload-extract-percent" in html for html in rendered_html))
        self.assertTrue(any("100%" in html for html in rendered_html))
        fake_status_text.empty.assert_called_once()

    def test_extract_uploaded_files_shows_percent_without_progress_bar_for_single_file(self):
        from src.frontend.components import upload as upload_mod

        fake_files = [
            SimpleNamespace(
                name="single.pdf",
                type="application/pdf",
                getvalue=lambda: b"%PDF-1.4",
            )
        ]
        response = Mock(ok=True)
        response.json.return_value = {
            "id": "imp-1",
            "record_key": "REC-1",
            "changes": [],
        }
        class _AttrDict(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__

        fake_session_state = _AttrDict({"upload_file_nonce": 0})
        fake_status_slot = Mock()
        fake_status_slot.container.return_value.__enter__ = Mock(return_value=None)
        fake_status_slot.container.return_value.__exit__ = Mock(return_value=False)
        fake_status_text = Mock()

        with patch.object(upload_mod.st, "session_state", fake_session_state), patch.object(
            upload_mod.st, "progress"
        ) as progress_init, patch.object(
            upload_mod.st, "empty", return_value=fake_status_text
        ), patch.object(
            upload_mod.requests, "post", return_value=response
        ), patch.object(
            upload_mod, "_load_pending_imports"
        ), patch.object(
            upload_mod._load_existing_categories, "clear"
        ):
            upload_mod._extract_uploaded_files(fake_files, "hr", fake_status_slot)

        progress_init.assert_not_called()
        rendered_html = [
            call.args[0] for call in fake_status_text.markdown.call_args_list
        ]
        self.assertTrue(any("Extracting single.pdf" in html for html in rendered_html))
        self.assertTrue(any("0%" in html for html in rendered_html))
        self.assertTrue(any("100%" in html for html in rendered_html))
        fake_status_text.empty.assert_called_once()

    def test_upload_popup_enables_multi_file_uploader(self):
        from src.frontend.components import upload as upload_mod

        fake_st = Mock()
        fake_st.session_state = {"pending_dataset_imports": []}
        fake_st.selectbox.return_value = "hr"
        fake_st.file_uploader.return_value = []
        fake_st.button.return_value = False
        fake_st.container.return_value.__enter__ = Mock(return_value=None)
        fake_st.container.return_value.__exit__ = Mock(return_value=False)

        with patch.object(upload_mod, "st", fake_st), patch.object(
            upload_mod, "_load_existing_categories", return_value=["hr"]
        ):
            upload_mod._render_staging_form()

        fake_st.file_uploader.assert_called_once()
        self.assertTrue(
            fake_st.file_uploader.call_args.kwargs.get("accept_multiple_files")
        )

    def test_extract_clears_review_slot_before_extracting(self):
        from src.frontend.components import upload as upload_mod

        events: list[str] = []
        fake_notice_slot = Mock()
        fake_status_slot = Mock()
        fake_review_slot = Mock()
        fake_review_slot.empty.side_effect = lambda: events.append("review_empty")
        fake_review_slot.caption.side_effect = lambda msg: events.append(f"caption:{msg}")

        fake_st = Mock()
        fake_st.session_state = {"pending_dataset_imports": []}
        fake_st.container.return_value.__enter__ = Mock(return_value=None)
        fake_st.container.return_value.__exit__ = Mock(return_value=False)
        fake_st.button.return_value = False
        fake_st.empty.side_effect = [fake_notice_slot, fake_review_slot]

        def _fake_rerun():
            events.append("rerun")
            raise RuntimeError("rerun-called")

        fake_st.rerun.side_effect = _fake_rerun
        uploaded_files = [SimpleNamespace(name="doc.pdf")]

        with patch.object(upload_mod, "st", fake_st), patch.object(
            upload_mod,
            "_render_staging_form",
            return_value=(True, False, uploaded_files, "hr", fake_status_slot),
        ), patch.object(
            upload_mod,
            "_extract_uploaded_files",
            side_effect=lambda *args: events.append("extract"),
        ) as extract_mock:
            with self.assertRaisesRegex(RuntimeError, "rerun-called"):
                upload_mod.render_upload_popup()

        extract_mock.assert_called_once_with(uploaded_files, "hr", fake_status_slot)
        self.assertEqual(events, ["review_empty", "extract", "rerun"])

    def test_build_extracting_status_html_escapes_filename_and_is_single_line(self):
        from src.frontend.components import upload as upload_mod

        single_html = upload_mod._build_extracting_status_html(
            'report <"1">.pdf', 1, 1
        )
        self.assertNotIn("\n", single_html)
        self.assertIn("upload-extract-status", single_html)
        self.assertIn("upload-extract-label", single_html)
        self.assertIn("upload-extract-dots", single_html)
        self.assertIn("upload-extract-percent", single_html)
        self.assertIn("0%", single_html)
        self.assertNotIn("upload-extract-spinner", single_html)
        self.assertNotIn("upload-extract-bar", single_html)
        self.assertIn("Extracting report &lt;&quot;1&quot;&gt;.pdf", single_html)

        multi_html = upload_mod._build_extracting_status_html("part2.pdf", 2, 3, 67)
        self.assertNotIn("\n", multi_html)
        self.assertIn("Extracting (2/3): part2.pdf", multi_html)
        self.assertIn("67%", multi_html)

    def test_extract_disables_extract_and_refresh_buttons_while_extracting(self):
        from src.frontend.components import upload as upload_mod

        fake_st = Mock()
        fake_st.session_state = {
            "pending_dataset_imports": [],
            "upload_extraction_in_progress": True,
        }
        fake_st.selectbox.return_value = "hr"
        fake_st.file_uploader.return_value = [SimpleNamespace(name="doc.pdf")]
        fake_st.button.return_value = False
        fake_st.container.return_value.__enter__ = Mock(return_value=None)
        fake_st.container.return_value.__exit__ = Mock(return_value=False)

        with patch.object(upload_mod, "st", fake_st), patch.object(
            upload_mod, "_load_existing_categories", return_value=["hr"]
        ):
            (
                should_extract,
                _refresh_clicked,
                _files,
                _category,
                _status_slot,
            ) = upload_mod._render_staging_form()

        self.assertTrue(should_extract)
        button_calls = {
            call.kwargs["key"]: call.kwargs
            for call in fake_st.button.call_args_list
        }
        self.assertTrue(button_calls["stage_dataset_upload"]["disabled"])
        self.assertIs(
            button_calls["stage_dataset_upload"]["on_click"],
            upload_mod._start_extraction,
        )
        self.assertTrue(button_calls["refresh_pending_reviews"]["disabled"])

        fake_st2 = Mock()
        fake_st2.session_state = {
            "pending_dataset_imports": [],
            "upload_extraction_in_progress": True,
        }
        fake_st2.container.return_value.__enter__ = Mock(return_value=None)
        fake_st2.container.return_value.__exit__ = Mock(return_value=False)
        fake_st2.button.return_value = False
        fake_st2.empty.side_effect = [Mock(), Mock()]

        with patch.object(upload_mod, "st", fake_st2), patch.object(
            upload_mod,
            "_render_staging_form",
            return_value=(
                True,
                False,
                [SimpleNamespace(name="doc.pdf")],
                "hr",
                Mock(),
            ),
        ), patch.object(
            upload_mod,
            "_extract_uploaded_files",
            side_effect=RuntimeError("boom"),
        ):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                upload_mod.render_upload_popup()

        self.assertFalse(fake_st2.session_state["upload_extraction_in_progress"])

    def test_upload_popup_hides_staged_success_banner_but_shows_errors(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(self._run_review_app)
        app.session_state["pending_dataset_imports"] = self._sample_imports()[:1]
        app.session_state["chat_upload_results"] = [
            {"filename": "ok.pdf", "record_key": "DOC-1", "changes": [{"field": "title"}]},
            {"filename": "bad.pdf", "error": "Extraction failed"},
        ]
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ):
            app.run()

        self.assertFalse(
            any("Staged " in msg.value for msg in app.success)
        )
        self.assertFalse(
            any("Staged " in msg.value for msg in app.warning)
        )
        self.assertTrue(
            any("bad.pdf: Extraction failed" in msg.value for msg in app.error)
        )
        self.assertFalse(
            any(
                "Only approved documents integrate into the records." in md.value
                for md in app.markdown
            )
        )

    def test_extracted_record_edit_undo_redo_and_save(self):
        from streamlit.testing.v1 import AppTest

        sample = {
            **self._sample_imports()[1],
            "record_key": "DOC-2",
            "extracted": {
                **self._sample_imports()[1]["extracted"],
                "record_key": "DOC-2",
                "sections": [{"heading": "Overview", "content": "Details."}],
            },
        }
        app = AppTest.from_function(self._run_review_app)
        app.session_state["pending_dataset_imports"] = [sample]
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ):
            app.run()

        # Enter edit mode
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ):
            next(
                btn for btn in app.button if btn.key == "edit_extracted_imp-2"
            ).click().run()

        undo_btn = next(
            btn for btn in app.button if btn.key == "undo_extracted_imp-2"
        )
        redo_btn = next(
            btn for btn in app.button if btn.key == "redo_extracted_imp-2"
        )
        approve_btn = next(
            btn for btn in app.button if btn.key == "approve_import_imp-2"
        )
        self.assertTrue(undo_btn.disabled)
        self.assertTrue(redo_btn.disabled)
        self.assertTrue(approve_btn.disabled)

        # Modify Title
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ):
            next(
                inp for inp in app.text_input if inp.key.endswith("_title")
            ).input("Edited Title").run()

        undo_btn = next(
            btn for btn in app.button if btn.key == "undo_extracted_imp-2"
        )
        self.assertFalse(undo_btn.disabled)

        # Undo restores original title and enables Redo
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ):
            undo_btn.click().run()

        self.assertEqual(
            next(
                inp for inp in app.text_input if inp.key.endswith("_title")
            ).value,
            sample["extracted"]["title"],
        )
        redo_btn = next(
            btn for btn in app.button if btn.key == "redo_extracted_imp-2"
        )
        self.assertFalse(redo_btn.disabled)

        # Redo reapplies Edited Title
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ):
            redo_btn.click().run()

        self.assertEqual(
            next(
                inp for inp in app.text_input if inp.key.endswith("_title")
            ).value,
            "Edited Title",
        )

        # Save calls PUT and updates pending_dataset_imports
        updated_import = {
            **sample,
            "extracted": {**sample["extracted"], "title": "Edited Title"},
        }
        put_response = SimpleNamespace(ok=True, json=lambda: updated_import)
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ), patch(
            "src.frontend.components.upload.requests.put",
            return_value=put_response,
        ) as put_mock:
            next(
                btn for btn in app.button if btn.key == "save_extracted_imp-2"
            ).click().run()

        put_mock.assert_called_once()
        self.assertEqual(
            put_mock.call_args.kwargs["json"]["extracted"]["title"],
            "Edited Title",
        )
        self.assertEqual(
            app.session_state["pending_dataset_imports"][0]["extracted"]["title"],
            "Edited Title",
        )
        self.assertNotIn("extracted_edit_state_imp-2", app.session_state)
        self.assertTrue(app.session_state["extracted_record_open_imp-2"])
        button_keys = {btn.key for btn in app.button}
        self.assertIn("edit_extracted_imp-2", button_keys)
        self.assertNotIn("undo_extracted_imp-2", button_keys)
        self.assertNotIn("redo_extracted_imp-2", button_keys)
        self.assertNotIn("cancel_extracted_imp-2", button_keys)
        self.assertNotIn("save_extracted_imp-2", button_keys)
        self.assertFalse(
            next(btn for btn in app.button if btn.key == "approve_import_imp-2").disabled
        )
        self.assertTrue(
            any("Extracted record updated." in msg.value for msg in app.success)
        )
        self.assertFalse(
            any(
                "Only approved documents integrate into the records." in md.value
                for md in app.markdown
            )
        )

        # Re-enter edit mode, change Title, then Cancel returns to view mode
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ):
            next(
                btn for btn in app.button if btn.key == "edit_extracted_imp-2"
            ).click().run()
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ):
            next(
                inp for inp in app.text_input if inp.key.endswith("_title")
            ).input("Discarded Title").run()
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ):
            next(
                btn for btn in app.button if btn.key == "cancel_extracted_imp-2"
            ).click().run()

        self.assertNotIn("extracted_edit_state_imp-2", app.session_state)
        self.assertTrue(app.session_state["extracted_record_open_imp-2"])
        button_keys = {btn.key for btn in app.button}
        self.assertIn("edit_extracted_imp-2", button_keys)
        self.assertNotIn("save_extracted_imp-2", button_keys)
        self.assertEqual(
            app.session_state["pending_dataset_imports"][0]["extracted"]["title"],
            "Edited Title",
        )
        self.assertTrue(
            any(
                "Only approved documents integrate into the records." in md.value
                for md in app.markdown
            )
        )


class OpenUploadedFileTests(unittest.TestCase):
    @staticmethod
    def _doc(record_key: str, title: str, category: str = "reading"):
        from src.agent.ingestion.ocr import ExtractedDatasetDocument

        return ExtractedDatasetDocument.model_validate(
            {
                "record_key": record_key,
                "title": title,
                "category": category,
                "summary": f"Summary for {title}.",
                "sections": [{"heading": "Overview", "content": f"Details of {title}."}],
                "qa_pairs": [],
            }
        )

    def test_parse_open_file_command(self):
        self.assertEqual(
            parse_open_file_command("Open Great-Horned Owls"),
            ("Great-Horned Owls", False),
        )
        self.assertEqual(
            parse_open_file_command("open file Great-Horned Owls.pdf"),
            ("Great-Horned Owls.pdf", True),
        )
        self.assertEqual(
            parse_open_file_command('Please read document "Great-Horned Owls"!'),
            ("Great-Horned Owls", True),
        )
        self.assertIsNone(parse_open_file_command("How do I open a ticket?"))

    def test_find_uploaded_file_matches_stem_prefers_approved_and_excludes_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            pending = store.create_import(
                "Great-Horned Owls.pdf",
                b"%PDF-1.4 pending",
                self._doc("OWL-PENDING", "Great-Horned Owls Draft"),
                media_type="application/pdf",
            )
            approved = store.create_import(
                "Great-Horned Owls.pdf",
                b"%PDF-1.4 approved",
                self._doc("OWL-1", "Great-Horned Owls"),
                media_type="application/pdf",
            )
            store.review(approved["id"], "approve", "reviewer-1")

            rejected = store.create_import(
                "Snowy Owl.pdf",
                b"%PDF-1.4 rejected",
                self._doc("OWL-REJ", "Snowy Owl"),
                media_type="application/pdf",
            )
            store.review(rejected["id"], "reject", "reviewer-1")

            match = store.find_uploaded_file("great horned owls")
            self.assertIsNotNone(match)
            self.assertEqual(match["import_id"], approved["id"])
            self.assertEqual(match["status"], "approved")
            self.assertNotEqual(match["import_id"], pending["id"])
            self.assertIsNone(store.find_uploaded_file("Snowy Owl"))

    def test_initialize_backfills_file_links_for_existing_approved_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = (
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            store = ManualUploadStore(*paths)
            staged = store.create_import(
                "Great-Horned Owls.pdf",
                b"%PDF-1.4 data",
                self._doc("OWL-1", "Great-Horned Owls"),
            )
            store.review(staged["id"], "approve", "reviewer-1")

            conn = sqlite3.connect(paths[0])
            try:
                conn.execute(
                    "UPDATE approved_dataset_records "
                    "SET import_id = NULL, source_filename = NULL, "
                    "original_path = NULL, media_type = NULL"
                )
                conn.execute("UPDATE dataset_imports SET media_type = NULL")
                conn.commit()
            finally:
                conn.close()

            reloaded = ManualUploadStore(*paths)
            found = reloaded.find_uploaded_file("Great-Horned Owls")
            self.assertIsNotNone(found)
            self.assertEqual(found["import_id"], staged["id"])
            self.assertEqual(found["media_type"], "application/pdf")

    def test_api_serves_uploaded_file_inline_and_returns_404_for_missing(self):
        from fastapi.testclient import TestClient
        from src.api import conn as api_conn

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            pdf_bytes = b"%PDF-1.4 hello owl"
            staged = store.create_import(
                "Great-Horned Owls.pdf",
                pdf_bytes,
                self._doc("OWL-1", "Great-Horned Owls"),
                media_type="application/pdf",
            )
            with patch.object(api_conn, "upload_store", store):
                client = TestClient(api_conn.app)
                ok = client.get(f"/datasets/imports/{staged['id']}/file")
                missing = client.get("/datasets/imports/does-not-exist/file")

            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.content, pdf_bytes)
            self.assertEqual(ok.headers["content-type"], "application/pdf")
            self.assertIn("inline;", ok.headers["content-disposition"])
            self.assertIn("Great-Horned Owls.pdf", ok.headers["content-disposition"])
            self.assertEqual(missing.status_code, 404)

    def test_pipeline_open_uploaded_file_command_and_fallthrough(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            staged = store.create_import(
                "Great-Horned Owls.pdf",
                b"%PDF-1.4 owl",
                self._doc("OWL-1", "Great-Horned Owls"),
                media_type="application/pdf",
            )
            store.review(staged["id"], "approve", "reviewer-1")

            pipeline = RAGPipeline.__new__(RAGPipeline)
            pipeline.upload_store = store
            pipeline.refresh_knowledge = Mock()
            pipeline.chunks = [
                {
                    "text": "Second paragraph.",
                    "doc_id": "Great-Horned Owls",
                    "category": "reading",
                    "section": "GREAT-HORNED OWLS",
                    "chunk_idx": 1,
                },
                {
                    "text": "First paragraph.",
                    "doc_id": "Great-Horned Owls",
                    "category": "reading",
                    "section": "GREAT-HORNED OWLS",
                    "chunk_idx": 0,
                },
                {
                    "text": "Unrelated chunk.",
                    "doc_id": "other_doc",
                    "category": "reading",
                    "section": "OTHER",
                    "chunk_idx": 0,
                },
            ]

            chunks = pipeline._retrieve_for_open_command("Open Great-Horned Owls")
            self.assertIsNotNone(chunks)
            self.assertEqual(
                [chunk["text"] for chunk in chunks],
                ["First paragraph.", "Second paragraph."],
            )
            self.assertEqual(
                chunks[0]["meta"]["doc_id"],
                "Great-Horned Owls",
            )
            self.assertIsNone(
                pipeline._retrieve_for_open_command("Open a support ticket")
            )
            self.assertIsNone(
                pipeline._retrieve_for_open_command("Open file Unknown Doc")
            )

    def test_pipeline_resolve_source_links_only_links_uploaded_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            staged = store.create_import(
                "Great-horned Owls.pdf",
                b"%PDF-1.4 owl",
                self._doc("OWL-1", "Great-horned Owls"),
                media_type="application/pdf",
            )
            store.review(staged["id"], "approve", "reviewer-1")

            pipeline = RAGPipeline.__new__(RAGPipeline)
            pipeline.upload_store = store

            links = pipeline._resolve_source_links(
                ["Great-horned Owls", "product_overview", "Great-horned Owls"]
            )
            self.assertEqual(list(links.keys()), ["Great-horned Owls"])
            self.assertEqual(links["Great-horned Owls"]["record_key"], "OWL-1")
            self.assertEqual(
                links["Great-horned Owls"]["url"],
                f"/datasets/imports/{staged['id']}/file",
            )

    def test_format_answer_hyperlinks_uploaded_sources_only(self):
        from src.frontend.components.chat import format_answer

        source_links = {
            "Great-horned Owls": {
                "filename": "Great-horned Owls.pdf",
                "record_key": "Great-horned Owls",
                "url": "/datasets/imports/imp-owl/file",
            }
        }
        bracketed = format_answer(
            "They hoot at dusk.\n\nSource: [Great-horned Owls | GREAT-HORNED OWLS]",
            source_links=source_links,
        )
        self.assertEqual(
            bracketed,
            "They hoot at dusk.\n\n"
            "*Source: [Great-horned Owls]"
            "(http://localhost:8000/datasets/imports/imp-owl/file)*",
        )
        renamed_file = format_answer(
            "Answer.\n\nSource: [page_01 | GREAT-HORNED OWLS], [page_01 | Summary]",
            source_links={
                "page_01": {
                    "filename": "page_01.pdf",
                    "record_key": "Great-horned Owls",
                    "url": "/datasets/imports/imp-owl/file",
                }
            },
        )
        self.assertEqual(
            renamed_file,
            "Answer.\n\n"
            "*Source: [Great-horned Owls]"
            "(http://localhost:8000/datasets/imports/imp-owl/file)*",
        )
        mixed = format_answer(
            "Answer.\n\nSource: Great-horned Owls, product_overview",
            source_links=source_links,
        )
        self.assertEqual(
            mixed,
            "Answer.\n\n"
            "*Source: [Great-horned Owls]"
            "(http://localhost:8000/datasets/imports/imp-owl/file), product_overview*",
        )
        unlinked = format_answer(
            "They hoot at dusk.\n\nSource: [Great-horned Owls | GREAT-HORNED OWLS]"
        )
        self.assertEqual(
            unlinked,
            "They hoot at dusk.\n\n*Source: Great-horned Owls*",
        )
        legacy_no_record_key = format_answer(
            "They hoot at dusk.\n\nSource: [Great-horned Owls | GREAT-HORNED OWLS]",
            source_links={
                "Great-horned Owls": {
                    "filename": "Great-horned Owls.pdf",
                    "title": "GREAT-HORNED OWLS",
                    "url": "/datasets/imports/imp-owl/file",
                }
            },
        )
        self.assertEqual(
            legacy_no_record_key,
            "They hoot at dusk.\n\n"
            "*Source: [Great-horned Owls]"
            "(http://localhost:8000/datasets/imports/imp-owl/file)*",
        )

    def test_format_answer_wraps_title_and_body_paragraphs_without_breaking_markdown(self):
        from src.frontend.components.chat import format_answer

        polar_bear = (
            'Here is the passage for "The Polar Bear":\n\n'
            "THE POLAR BEAR\n"
            "The polar bear makes its home in the cold and icy Arctic.\n\n"
            "Source: 013 - The Polar Bear"
        )
        self.assertEqual(
            format_answer(polar_bear),
            'Here is the passage for "The Polar Bear":\n\n'
            "THE POLAR BEAR\n\n"
            "The polar bear makes its home in the cold and icy Arctic.\n\n"
            "*Source: 013 - The Polar Bear*",
        )

        crow = (
            "The Crow\n"
            "You can find crows almost any place.\n"
            "Crows can live in forests.\n"
            "Source: 012 - The Crow"
        )
        self.assertEqual(
            format_answer(crow),
            "The Crow\n\n"
            "You can find crows almost any place.\n\n"
            "Crows can live in forests.\n\n"
            "*Source: 012 - The Crow*",
        )

        structured = (
            "- item one\n"
            "- item two\n\n"
            "| a | b |\n"
            "| - | - |\n\n"
            "> quote line 1\n"
            "> quote line 2\n\n"
            "```text\n"
            "line 1\n"
            "line 2\n"
            "```"
        )
        self.assertEqual(format_answer(structured), structured)

    def test_find_uploaded_files_returns_all_tied_matches_and_disambiguates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            first = store.create_import(
                "Introduction-1.pdf",
                b"%PDF-1.4 intro 1",
                self._doc("INTRO-1", "Introduction"),
                media_type="application/pdf",
            )
            store.review(first["id"], "approve", "reviewer-1")

            second = store.create_import(
                "Introduction-2.pdf",
                b"%PDF-1.4 intro 2",
                self._doc("INTRO-2", "Introduction"),
                media_type="application/pdf",
            )
            store.review(second["id"], "approve", "reviewer-1")

            pending_only = store.create_import(
                "Introduction-3.pdf",
                b"%PDF-1.4 intro 3",
                self._doc("INTRO-3", "Introduction"),
                media_type="application/pdf",
            )

            matches = store.find_uploaded_files("Introduction")
            self.assertEqual(len(matches), 2)
            self.assertEqual(
                {m["filename"] for m in matches},
                {"Introduction-1.pdf", "Introduction-2.pdf"},
            )
            self.assertNotIn(pending_only["id"], {m["import_id"] for m in matches})

            pipeline = RAGPipeline.__new__(RAGPipeline)
            pipeline.upload_store = store
            disambig = pipeline._disambiguate_open_command("Open Introduction")
            self.assertIsNotNone(disambig)
            self.assertEqual(len(disambig["clarification_options"]), 2)
            self.assertEqual(
                {opt["question"] for opt in disambig["clarification_options"]},
                {"Open Introduction-1.pdf", "Open Introduction-2.pdf"},
            )
            self.assertIsNone(pipeline._retrieve_for_open_command("Open Introduction"))

            unique = store.create_import(
                "Great-Horned Owls.pdf",
                b"%PDF-1.4 owl",
                self._doc("OWL-1", "Great-Horned Owls"),
                media_type="application/pdf",
            )
            store.review(unique["id"], "approve", "reviewer-1")
            self.assertIsNone(
                pipeline._disambiguate_open_command("Open Great-Horned Owls")
            )

    def test_extract_clarification_options_parses_option_lines(self):
        clean, options = _extract_clarification_options(
            "Multiple documents match your request. Which one do you mean?\n"
            "Option: Open Introduction-1.pdf\n"
            "- Option: Open Introduction-2.pdf\n"
        )
        self.assertEqual(
            clean,
            "Multiple documents match your request. Which one do you mean?",
        )
        self.assertEqual(
            options,
            [
                {"label": "Open Introduction-1.pdf", "question": "Open Introduction-1.pdf"},
                {"label": "Open Introduction-2.pdf", "question": "Open Introduction-2.pdf"},
            ],
        )

        normal_text = "Cats are small domestic mammals.\n\nSource: [Cats]"
        kept, none_opts = _extract_clarification_options(normal_text)
        self.assertEqual(kept, normal_text)
        self.assertEqual(none_opts, [])

    def test_categories_endpoint_prioritizes_upload_and_staged_categories(self):
        from fastapi.testclient import TestClient
        from src.api import conn as api_conn

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            (root / "dataset" / "record" / "dailywarmups-1").mkdir(parents=True)
            staged = store.create_import(
                "notes.pdf",
                b"%PDF-1.4 notes",
                self._doc("NOTE-1", "Notes", category="biology-notes"),
                media_type="application/pdf",
            )
            rejected = store.create_import(
                "skip.pdf",
                b"%PDF-1.4 skip",
                self._doc("SKIP-1", "Skip", category="rejected-cat"),
                media_type="application/pdf",
            )
            store.review(rejected["id"], "reject", "reviewer-1")

            engine = Mock()
            engine.chunks = [
                {"category": "features"},
                {"category": "dailywarmups-1"},
                {"category": "product"},
            ]
            with patch.object(api_conn, "upload_store", store), patch.object(
                api_conn, "get_engine", return_value=engine
            ) as get_engine_mock:
                client = TestClient(api_conn.app)
                response = client.get("/categories")
                upload_response = client.get("/categories", params={"scope": "upload"})

            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                response.json()["categories"],
                ["biology-notes", "dailywarmups-1", "features", "product"],
            )
            self.assertEqual(upload_response.status_code, 200)
            self.assertEqual(
                upload_response.json(),
                {"categories": ["biology-notes", "dailywarmups-1"]},
            )
            get_engine_mock.assert_called_once()
            self.assertIsNotNone(staged["id"])

    def test_upload_popup_renders_searchable_category_selectbox(self):
        from streamlit.testing.v1 import AppTest

        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["dailywarmups-1"],
        ):
            app = AppTest.from_function(UploadReviewQueueTests._run_review_app)
            app.session_state["pending_dataset_imports"] = []
            app.run()

        self.assertEqual(len(app.selectbox), 1)
        box = app.selectbox[0]
        self.assertEqual(box.label, "Category")
        self.assertEqual(box.options, ["dailywarmups-1"])
        self.assertEqual(box.value, "dailywarmups-1")


class MultiFileUploadApiTests(unittest.TestCase):
    @staticmethod
    def _doc(record_key: str, title: str, category: str = "hr"):
        from src.agent.ingestion.ocr import ExtractedDatasetDocument

        return ExtractedDatasetDocument.model_validate(
            {
                "record_key": record_key,
                "title": title,
                "category": category,
                "summary": f"Summary for {title}.",
                "sections": [{"heading": "Overview", "content": f"Details of {title}."}],
                "qa_pairs": [],
            }
        )

    def test_batch_upload_endpoint_stages_valid_files_and_reports_partial_errors(self):
        from fastapi.testclient import TestClient
        from src.api import conn as api_conn

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            engine = Mock()
            engine.gateway = Mock()
            extracted_docs = [
                self._doc("DOC-1", "First Doc"),
                self._doc("DOC-2", "Second Doc"),
            ]
            with patch.object(api_conn, "upload_store", store), patch.object(
                api_conn, "get_engine", return_value=engine
            ), patch.object(
                api_conn, "extract_dataset_document", side_effect=extracted_docs
            ) as extract_mock:
                client = TestClient(api_conn.app)
                response = client.post(
                    "/datasets/imports/batch",
                    data={"category": "hr"},
                    files=[
                        ("files", ("first.txt", b"hello world", "text/plain")),
                        ("files", ("second.md", b"# Second", "application/octet-stream")),
                        ("files", ("bad.exe", b"binary", "application/octet-stream")),
                    ],
                )

            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["total"], 3)
            self.assertEqual(payload["succeeded"], 2)
            self.assertEqual(payload["failed"], 1)
            self.assertEqual(extract_mock.call_count, 2)
            self.assertTrue(payload["results"][0]["ok"])
            self.assertTrue(payload["results"][1]["ok"])
            self.assertEqual(
                payload["results"][1]["import"]["media_type"], "text/markdown"
            )
            self.assertFalse(payload["results"][2]["ok"])
            self.assertEqual(payload["results"][2]["status_code"], 415)
            self.assertEqual(len(store.list_imports("pending")), 2)

    def test_batch_review_endpoint_approves_multiple_and_refreshes_once(self):
        from fastapi.testclient import TestClient
        from src.api import conn as api_conn

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            first = store.create_import(
                "policy.txt", b"first", self._doc("REC-1", "First Policy")
            )
            second = store.create_import(
                "guide.txt", b"second", self._doc("REC-2", "Guide")
            )
            colliding = store.create_import(
                "policy.pdf", b"third", self._doc("REC-3", "Colliding Policy")
            )
            engine = Mock()
            with patch.object(api_conn, "upload_store", store), patch.object(
                api_conn, "get_engine", return_value=engine
            ):
                client = TestClient(api_conn.app)
                response = client.post(
                    "/datasets/imports/review-batch",
                    json={
                        "import_ids": [first["id"], second["id"], colliding["id"]],
                        "decision": "approve",
                        "reviewer": "hr-reviewer",
                        "reason": "Batch check",
                    },
                )

            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["total"], 3)
            self.assertEqual(payload["succeeded"], 2)
            self.assertEqual(payload["failed"], 1)
            self.assertIsNone(payload["warning"])
            engine.refresh_knowledge.assert_called_once()
            self.assertTrue(payload["results"][0]["ok"])
            self.assertTrue(payload["results"][1]["ok"])
            self.assertFalse(payload["results"][2]["ok"])
            self.assertEqual(payload["results"][2]["status_code"], 409)
            self.assertIn("already exists", payload["results"][2]["error"])

    def test_update_extracted_endpoint_edits_pending_import_and_approves_edited_content(self):
        from fastapi.testclient import TestClient
        from src.api import conn as api_conn

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            staged = store.create_import(
                "policy.txt", b"original", self._doc("REC-1", "Original Title")
            )
            updated_extracted = {
                **staged["extracted"],
                "title": "Updated Title",
                "summary": "Updated summary text.",
                "sections": [
                    {"heading": "Overview", "content": "Updated section content."}
                ],
            }
            with patch.object(api_conn, "upload_store", store):
                client = TestClient(api_conn.app)
                missing_resp = client.put(
                    "/datasets/imports/does-not-exist",
                    json={"extracted": updated_extracted, "editor": "alice"},
                )
                self.assertEqual(missing_resp.status_code, 404)

                put_resp = client.put(
                    f"/datasets/imports/{staged['id']}",
                    json={"extracted": updated_extracted, "editor": "alice"},
                )
                self.assertEqual(put_resp.status_code, 200)
                saved = put_resp.json()
                self.assertEqual(saved["extracted"]["title"], "Updated Title")
                self.assertEqual(
                    saved["extracted"]["summary"], "Updated summary text."
                )
                self.assertTrue(
                    any(
                        ev["event"] == "edited"
                        and ev["import_id"] == staged["id"]
                        and ev["actor"] == "alice"
                        for ev in store.list_audit_events()
                    )
                )

                store.review(staged["id"], "approve", "reviewer-1")
                category_slug = saved["extracted"]["category"]
                dataset_text = (
                    root / "dataset" / "record" / category_slug / "policy.txt"
                ).read_text(encoding="utf-8")
                self.assertIn("# Updated Title", dataset_text)
                self.assertIn("Updated summary text.", dataset_text)
                self.assertIn("Updated section content.", dataset_text)

                conflict_resp = client.put(
                    f"/datasets/imports/{staged['id']}",
                    json={"extracted": updated_extracted, "editor": "alice"},
                )
                self.assertEqual(conflict_resp.status_code, 409)


class VietnameseOCRSupportTests(unittest.TestCase):
    def test_extraction_prompt_preserves_vietnamese_and_normalizes_nfd_to_nfc(self):
        import unicodedata
        from src.agent.rag.prompts import load_extraction_prompt

        system, user_tpl, retry = load_extraction_prompt()
        self.assertIn("Vietnamese", system)
        self.assertIn("never translate Vietnamese", system)
        self.assertIn("diacritics", user_tpl)
        self.assertIn("Vietnamese", retry)

        nfd_title = unicodedata.normalize("NFD", "Quyết định nghỉ phép năm 2026")
        nfd_body = unicodedata.normalize("NFD", "Nhân viên được nghỉ 12 ngày mỗi năm.")
        payload = {
            "record_key": unicodedata.normalize("NFD", "Điều 1"),
            "title": nfd_title,
            "category": "hr",
            "effective_date": "2026-01-01",
            "summary": unicodedata.normalize("NFD", "Quy định về ngày nghỉ phép."),
            "sections": [{"heading": nfd_title, "content": nfd_body}],
            "qa_pairs": [
                {
                    "question": unicodedata.normalize("NFD", "Nhân viên được nghỉ mấy ngày?"),
                    "answer": unicodedata.normalize("NFD", "12 ngày mỗi năm."),
                }
            ],
        }
        gateway = Mock()
        gateway.complete.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=json.dumps(payload, ensure_ascii=False)),
                )
            ]
        )
        doc = extract_dataset_document(
            gateway,
            "Báo cáo nghỉ phép.pdf",
            "application/pdf",
            b"%PDF-1.4",
            "hr",
        )
        self.assertEqual(doc.title, unicodedata.normalize("NFC", nfd_title))
        self.assertEqual(doc.record_key, unicodedata.normalize("NFC", "Điều 1"))
        self.assertEqual(doc.sections[0].content, unicodedata.normalize("NFC", nfd_body))
        self.assertEqual(doc.qa_pairs[0].question, "Nhân viên được nghỉ mấy ngày?")

    def test_text_upload_decodes_utf8_and_cp1258_vietnamese(self):
        import unicodedata

        sample_text = "Báo cáo tài chính quý 1 năm 2026 — Đã duyệt."
        valid_payload = {
            "record_key": "BC-2026",
            "title": "Báo cáo tài chính",
            "category": "finance",
            "effective_date": None,
            "summary": "",
            "sections": [{"heading": "Nội dung", "content": sample_text}],
            "qa_pairs": [],
        }
        def _to_cp1258_bytes(text: str) -> bytes:
            tones = {"\u0300", "\u0301", "\u0303", "\u0309", "\u0323"}
            parts = []
            for ch in text:
                decomposed = unicodedata.normalize("NFD", ch)
                base = "".join(c for c in decomposed if c not in tones)
                tone = "".join(c for c in decomposed if c in tones)
                parts.append(unicodedata.normalize("NFC", base) + tone)
            return "".join(parts).encode("cp1258")

        for encoding in ("utf-8-sig", "cp1258"):
            with self.subTest(encoding=encoding):
                gateway = Mock()
                gateway.complete.return_value = SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            finish_reason="stop",
                            message=SimpleNamespace(
                                content=json.dumps(valid_payload, ensure_ascii=False)
                            ),
                        )
                    ]
                )
                encoded = (
                    _to_cp1258_bytes(sample_text)
                    if encoding == "cp1258"
                    else sample_text.encode(encoding)
                )
                doc = extract_dataset_document(
                    gateway,
                    "bao_cao.txt",
                    "text/plain",
                    encoded,
                    "finance",
                )
                self.assertEqual(doc.title, "Báo cáo tài chính")
                sent_user = gateway.complete.call_args.kwargs["messages"][1]["content"]
                self.assertIn(sample_text, sent_user)

    def test_vietnamese_filename_lookup_open_command_and_category_guidance(self):
        from src.agent.ingestion import parse_open_file_command
        from src.agent.ingestion.ocr import ExtractedDatasetDocument
        from src.agent.rag.prompts import build_category_guidance

        self.assertEqual(
            ManualUploadStore._safe_filename("Báo cáo tài chính 2026.pdf"),
            "Báo cáo tài chính 2026.pdf",
        )
        self.assertEqual(
            parse_open_file_command("Mở tài liệu Báo cáo tài chính"),
            ("Báo cáo tài chính", True),
        )
        self.assertEqual(
            parse_open_file_command("mở Báo cáo tài chính"),
            ("Báo cáo tài chính", False),
        )

        guidance = build_category_guidance(
            "noi-quy",
            [
                {"record_key": "Điều 1", "sections": [], "qa_pairs": []},
                {"record_key": "Điều 2", "sections": [], "qa_pairs": []},
            ],
        )
        self.assertIn('"Điều <number>"', guidance)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            doc = ExtractedDatasetDocument.model_validate(
                {
                    "record_key": "BC-01",
                    "title": "Báo cáo tài chính 2026",
                    "category": "tài-chính",
                    "effective_date": "2026-01-01",
                    "summary": "Tóm tắt",
                    "sections": [{"heading": "Tổng quan", "content": "Nội dung"}],
                    "qa_pairs": [],
                }
            )
            staged = store.create_import(
                "Báo cáo tài chính 2026.pdf",
                b"%PDF-1.4 vi",
                doc,
                media_type="application/pdf",
            )
            self.assertEqual(staged["filename"], "Báo cáo tài chính 2026.pdf")
            store.review(staged["id"], "approve", "reviewer-1")

            exact = store.find_uploaded_file("Báo cáo tài chính")
            folded = store.find_uploaded_file("bao cao tai chinh")
            self.assertIsNotNone(exact)
            self.assertIsNotNone(folded)
            self.assertEqual(exact["import_id"], staged["id"])
            self.assertEqual(folded["import_id"], staged["id"])

    def test_api_serves_vietnamese_filename_with_rfc5987_header(self):
        from fastapi.testclient import TestClient
        from urllib.parse import quote
        from src.agent.ingestion.ocr import ExtractedDatasetDocument
        from src.api import conn as api_conn

        filename = "Báo cáo tài chính 2026.pdf"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            doc = ExtractedDatasetDocument.model_validate(
                {
                    "record_key": "BC-2026",
                    "title": "Báo cáo tài chính 2026",
                    "category": "finance",
                    "effective_date": None,
                    "summary": "",
                    "sections": [{"heading": "Tổng quan", "content": "Nội dung"}],
                    "qa_pairs": [],
                }
            )
            staged = store.create_import(
                filename, b"%PDF-1.4 vietnamese", doc, media_type="application/pdf"
            )
            with patch.object(api_conn, "upload_store", store):
                client = TestClient(api_conn.app)
                resp = client.get(f"/datasets/imports/{staged['id']}/file")

            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.content, b"%PDF-1.4 vietnamese")
            disposition = resp.headers["content-disposition"]
            self.assertIn("inline;", disposition)
            self.assertIn(f"filename*=UTF-8''{quote(filename, safe='')}", disposition)

    def test_format_answer_matches_vietnamese_source_links(self):
        from src.frontend.components.chat import format_answer

        source_links = {
            "Báo cáo tài chính 2026": {
                "filename": "Báo cáo tài chính 2026.pdf",
                "record_key": "Báo cáo tài chính 2026",
                "url": "/datasets/imports/imp-vi/file",
            }
        }
        rendered = format_answer(
            "Doanh thu tăng 15%.\nSource: [bao cao tai chinh 2026]",
            source_links=source_links,
        )
        self.assertIn(
            "[Báo cáo tài chính 2026](http://localhost:8000/datasets/imports/imp-vi/file)",
            rendered,
        )


class ReviewerLearningPromptTests(unittest.TestCase):
    def test_approved_learning_prompt_and_template_are_saved_and_sent_on_next_extraction(self):
        from src.agent.ingestion.ocr import ExtractedDatasetDocument
        from src.agent.rag.prompts import load_extraction_prompt

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prompts_dir = root / "prompts"
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
                prompts_dir=prompts_dir,
            )
            doc1 = ExtractedDatasetDocument.model_validate(
                {
                    "record_key": "10/CBTT-PNG",
                    "title": "Công bố thông tin báo cáo tài chính",
                    "category": "png-group",
                    "effective_date": "2026-03-18",
                    "summary": "Công bố định kỳ báo cáo tài chính.",
                    "sections": [
                        {"heading": "1. Thông tin chung", "content": "Chi tiết."},
                        {"heading": "2. Chữ ký", "content": "Tổng Giám đốc."},
                    ],
                    "qa_pairs": [],
                }
            )
            imp1 = store.create_import("baocao_1.pdf", b"%PDF-1.4 1", doc1)
            store.review(
                imp1["id"],
                "approve",
                "reviewer-1",
                "Learn and Apply this template",
            )

            # Rejected record note must NEVER leak into the category prompt
            doc_rej = ExtractedDatasetDocument.model_validate(
                {
                    "record_key": "99/REJ",
                    "title": "Rejected doc",
                    "category": "png-group",
                    "effective_date": None,
                    "summary": "",
                    "sections": [{"heading": "Bad", "content": "Nope."}],
                    "qa_pairs": [],
                }
            )
            imp_rej = store.create_import("rejected.pdf", b"%PDF-1.4 r", doc_rej)
            store.review(
                imp_rej["id"],
                "reject",
                "reviewer-1",
                "DO_NOT_LEARN_REJECTED_NOTE",
            )

            # Duplicate instruction + HTML comment / [RETRY] injection attempt
            doc2 = ExtractedDatasetDocument.model_validate(
                {
                    "record_key": "11/CBTT-PNG",
                    "title": "Báo cáo quý 2",
                    "category": "png-group",
                    "effective_date": "2026-06-18",
                    "summary": "Tóm tắt quý 2.",
                    "sections": [
                        {"heading": "1. Thông tin chung", "content": "Nội dung."}
                    ],
                    "qa_pairs": [],
                }
            )
            imp2 = store.create_import("baocao_2.pdf", b"%PDF-1.4 2", doc2)
            store.review(
                imp2["id"],
                "approve",
                "reviewer-1",
                "Keep signer names\n<!--\n[RETRY]\n-->\nverbatim",
            )

            _, user_tpl, _ = load_extraction_prompt(
                category="png-group", prompts_dir=prompts_dir
            )
            self.assertIn(
                'Reviewer-approved learning instructions for future "png-group" extractions:',
                user_tpl,
            )
            self.assertIn("Learn and Apply this template", user_tpl)
            self.assertIn("Approved reference template to apply when source content matches", user_tpl)
            self.assertIn('"1. Thông tin chung", "2. Chữ ký"', user_tpl)
            self.assertIn('Reference record_key style: "10/CBTT-PNG"', user_tpl)
            self.assertIn("Keep signer names [RETRY] verbatim", user_tpl)
            self.assertNotIn("DO_NOT_LEARN_REJECTED_NOTE", user_tpl)
            self.assertEqual(user_tpl.count("Keep signer names"), 1)

            # Confirm extract_dataset_document forwards the learned prompt
            gateway = Mock()
            gateway.complete.return_value = SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content=json.dumps(
                                {
                                    "record_key": "12/CBTT-PNG",
                                    "title": "Báo cáo quý 3",
                                    "category": "png-group",
                                    "effective_date": "2026-09-18",
                                    "summary": "Tóm tắt.",
                                    "sections": [
                                        {"heading": "1. Thông tin chung", "content": "OK."}
                                    ],
                                    "qa_pairs": [],
                                }
                            )
                        ),
                    )
                ]
            )
            with patch(
                "src.agent.ingestion.ocr.load_extraction_prompt",
                wraps=lambda **kw: load_extraction_prompt(
                    prompts_dir=prompts_dir, **kw
                ),
            ):
                extract_dataset_document(
                    gateway, "baocao_3.txt", "text/plain", b"Body.", "png-group"
                )
            sent_user = gateway.complete.call_args.kwargs["messages"][1]["content"]
            self.assertIn("Learn and Apply this template", sent_user)
            self.assertIn('"1. Thông tin chung", "2. Chữ ký"', sent_user)

    def test_upload_review_ui_renders_learning_prompt_field(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_function(UploadReviewQueueTests._run_review_app)
        app.session_state["pending_dataset_imports"] = (
            UploadReviewQueueTests._sample_imports()[:1]
        )
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ):
            app.run()

        prompt_box = app.text_area(key="dataset_review_reason")
        self.assertEqual(
            prompt_box.label,
            "Learning prompt for future extractions (optional)",
        )
        self.assertIn("Learn this standard", prompt_box.placeholder)
        self.assertIn("Apply this template", prompt_box.placeholder)


class DuplicateUploadHandlingTests(unittest.TestCase):
    def _doc(self, record_key: str, title: str, content: str, category: str = "hr"):
        from src.agent.ingestion.ocr import ExtractedDatasetDocument

        return ExtractedDatasetDocument.model_validate(
            {
                "record_key": record_key,
                "title": title,
                "category": category,
                "effective_date": "2026-01-01",
                "summary": f"Summary for {title}.",
                "sections": [{"heading": "Overview", "content": content}],
                "qa_pairs": [],
            }
        )

    def test_pre_ocr_duplicate_file_rejected_unless_allow_duplicate_enabled(self):
        from fastapi.testclient import TestClient
        from src.api import conn as api_conn

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            file_bytes = b"same exact file content"
            staged = store.create_import(
                "policy.txt", file_bytes, self._doc("REC-1", "Policy v1", "Body v1")
            )
            store.review(staged["id"], "approve", "reviewer-1")

            fake_engine = Mock()
            fake_engine.gateway = Mock()
            with patch.object(api_conn, "upload_store", store), patch.object(
                api_conn, "get_engine", return_value=fake_engine
            ), patch.object(
                api_conn,
                "extract_dataset_document",
                return_value=self._doc("REC-1", "Policy v2", "Body v2"),
            ) as extract_mock:
                client = TestClient(api_conn.app)

                dup_single = client.post(
                    "/datasets/imports",
                    files={"file": ("policy.txt", file_bytes, "text/plain")},
                    data={"category": "hr", "allow_duplicate": "false"},
                )
                self.assertEqual(dup_single.status_code, 409)
                self.assertIn("Duplicate file", dup_single.json()["detail"])
                extract_mock.assert_not_called()

                dup_batch = client.post(
                    "/datasets/imports/batch",
                    files=[("files", ("policy.txt", file_bytes, "text/plain"))],
                    data={"category": "hr", "allow_duplicate": "false"},
                )
                self.assertEqual(dup_batch.status_code, 200)
                self.assertEqual(dup_batch.json()["failed"], 1)
                self.assertEqual(dup_batch.json()["results"][0]["status_code"], 409)
                extract_mock.assert_not_called()

                allowed = client.post(
                    "/datasets/imports",
                    files={"file": ("policy.txt", file_bytes, "text/plain")},
                    data={"category": "hr"},
                )
                self.assertEqual(allowed.status_code, 200)
                extract_mock.assert_called_once()
                self.assertIsNotNone(allowed.json()["current"])

    def test_reextracting_pending_record_replaces_old_pending_and_cleans_artifact(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
            )
            first = store.create_import(
                "draft1.pdf", b"%PDF-1.4 old", self._doc("REC-1", "Draft v1", "Old body")
            )
            old_dir = root / "uploads" / "hr" / first["id"]
            self.assertTrue(old_dir.exists())

            second = store.create_import(
                "draft2.pdf", b"%PDF-1.4 new", self._doc("REC-1", "Draft v2", "New body")
            )
            self.assertEqual(second["replaced_pending_count"], 1)
            self.assertFalse(old_dir.exists())
            pending = store.list_imports("pending")
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0]["id"], second["id"])
            self.assertEqual(pending[0]["extracted"]["title"], "Draft v2")
            self.assertTrue(
                any(
                    ev["event"] == "replaced_pending"
                    and ev["details"]["replaced_import_id"] == first["id"]
                    for ev in store.list_audit_events()
                )
            )

            # Approving updated record replaces existing approved value & file
            store.review(second["id"], "approve", "reviewer-1")
            third = store.create_import(
                "draft2.pdf", b"%PDF-1.4 v3", self._doc("REC-1", "Draft v3", "Updated body")
            )
            store.review(third["id"], "approve", "reviewer-2")
            text = (root / "dataset" / "record" / "hr" / "draft2.txt").read_text(
                encoding="utf-8"
            )
            self.assertIn("Updated body", text)
            self.assertNotIn("New body", text)

    def test_review_ui_shows_replacement_warning_and_diff_for_existing_record(self):
        from streamlit.testing.v1 import AppTest

        existing_item = {
            **UploadReviewQueueTests._sample_imports()[0],
            "current": {
                "record_key": "DOC-1",
                "title": "Old Policy",
                "category": "hr",
                "sections": [{"heading": "Overview", "content": "Old body"}],
                "qa_pairs": [],
            },
            "changes": [
                {
                    "field": "title",
                    "before": "Old Policy",
                    "after": "Policy One",
                }
            ],
        }
        app = AppTest.from_function(UploadReviewQueueTests._run_review_app)
        app.session_state["pending_dataset_imports"] = [existing_item]
        with patch(
            "src.frontend.components.upload._load_existing_categories",
            return_value=["hr"],
        ):
            app.run()

        self.assertTrue(
            any("Will replace existing approved record" in w.value for w in app.warning)
        )
        all_md = "\n".join(m.value for m in app.markdown)
        self.assertIn("Changes (old → new)", all_md)
        self.assertIn("Old Policy", all_md)
        self.assertIn("Policy One", all_md)
        self.assertEqual(len(app.checkbox), 0)


class TableExtractionAndLearningTests(unittest.TestCase):
    def test_normalize_markdown_tables_converts_raw_pipe_rows_and_preserves_prose(self):
        from src.agent.ingestion.ocr import (
            _normalize_extracted_payload,
            _normalize_markdown_tables,
        )

        raw = (
            "BÁO CÁO TÀI CHÍNH\n"
            "Đơn vị tính: VND\n\n"
            "CHỈ TIÊU | Mã số | Thuyết minh | Năm nay | Năm trước\n"
            "I. Lưu chuyển tiền từ hoạt động kinh doanh\n"
            "1. Doanh thu | 01 | VI.1 | 91.129 | 94.233\n"
            "2. Các khoản giảm trừ | 02 | | | \n"
            "Trong đó: chi phí lãi vay | 23 | | 95.114 | 174.368\n\n"
            "II. Lưu chuyển tiền từ hoạt động đầu tư\n"
            "3. Tiền chi mua sắm | 21 | V.9 | (619) | (3.695)\n\n"
            "Người lập: Trịnh Nguyễn Lâm Tuyền\n"
            "Tổng Giám đốc: Trần Phước Thiện Hoàng\n\n"
            "```\n"
            "col1 | col2 | col3\n"
            "a | b | c\n"
            "```"
        )
        normalized = _normalize_markdown_tables(raw)
        lines = normalized.splitlines()

        self.assertIn("| CHỈ TIÊU | Mã số | Thuyết minh | Năm nay | Năm trước |", lines)
        self.assertIn("| --- | --- | --- | --- | --- |", lines)
        self.assertIn("| I. Lưu chuyển tiền từ hoạt động kinh doanh |  |  |  |  |", lines)
        self.assertIn("| 1. Doanh thu | 01 | VI.1 | 91.129 | 94.233 |", lines)
        self.assertIn("| 2. Các khoản giảm trừ | 02 |  |  |  |", lines)
        self.assertIn("| Trong đó: chi phí lãi vay | 23 |  | 95.114 | 174.368 |", lines)
        self.assertIn("| II. Lưu chuyển tiền từ hoạt động đầu tư |  |  |  |  |", lines)
        self.assertIn("| 3. Tiền chi mua sắm | 21 | V.9 | (619) | (3.695) |", lines)
        # Signature lines stay outside table
        self.assertIn("Người lập: Trịnh Nguyễn Lâm Tuyền", lines)
        self.assertIn("Tổng Giám đốc: Trần Phước Thiện Hoàng", lines)
        # Fenced code block stays untouched
        self.assertIn("col1 | col2 | col3", lines)
        self.assertIn("a | b | c", lines)

        payload = _normalize_extracted_payload(
            {
                "record_key": "BC-5",
                "title": "Report",
                "category": "png-group",
                "effective_date": "2025-12-31",
                "summary": "",
                "sections": [{"heading": "KQKD", "content": raw}],
                "qa_pairs": [],
            },
            "report.pdf",
            "png-group",
        )
        self.assertIn("| --- | --- | --- | --- | --- |", payload["sections"][0]["content"])

    def test_category_guidance_learns_tables_and_reference_excerpt(self):
        from src.agent.rag.prompts import build_category_guidance

        doc = {
            "record_key": "PNG_Baocaotaichinh_4",
            "title": "Bảng cân đối kế toán",
            "category": "png-group",
            "effective_date": "2025-12-31",
            "summary": "Báo cáo tài chính hợp nhất.",
            "sections": [
                {
                    "heading": "BẢNG CÂN ĐỐI KẾ TOÁN",
                    "content": (
                        "Đơn vị tính: VND\n\n"
                        "| CHỈ TIÊU | Mã số | Thuyết minh | Số cuối năm | Số đầu năm |\n"
                        "| --- | --- | --- | --- | --- |\n"
                        "| I. Tiền | 110 | V.1 | 6.233 | 11.118 |\n"
                        "| 1. Doanh thu | 01 | VI.1 | 91.129 | 94.233 |\n"
                        "| 2. Giảm trừ | 02 | | | |\n"
                    ),
                }
            ],
            "qa_pairs": [],
        }
        guidance = build_category_guidance(
            "png-group",
            [doc],
            reviewer_instructions=[
                {"instruction": "Learn this standard", "document": doc}
            ],
        )
        self.assertIn("- tables: Format tabular data as valid GitHub-Flavored Markdown tables", guidance)
        self.assertIn("| CHỈ TIÊU | Mã số | Thuyết minh | Số cuối năm | Số đầu năm |", guidance)
        self.assertIn("- Reference table format", guidance)
        self.assertIn("  | --- | --- | --- | --- | --- |", guidance)
        self.assertIn("  | 2. Giảm trừ | 02 |  |  |  |", guidance)

    def test_sync_missing_category_prompts_refreshes_stale_learned_block_preserving_notes(self):
        from src.agent.ingestion.ocr import ExtractedDatasetDocument
        from src.agent.rag.prompts import _LEARNED_END, _LEARNED_START

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prompts_dir = root / "prompts"
            store = ManualUploadStore(
                root / "uploads.sqlite3",
                root / "uploads",
                root / "dataset",
                root / "audit.jsonl",
                prompts_dir=prompts_dir,
            )
            doc = ExtractedDatasetDocument.model_validate(
                {
                    "record_key": "FIN-1",
                    "title": "Balance Sheet",
                    "category": "png-group",
                    "effective_date": "2025-12-31",
                    "summary": "Summary.",
                    "sections": [
                        {
                            "heading": "Balance Sheet",
                            "content": (
                                "| ITEM | Code | Amount |\n"
                                "| --- | --- | --- |\n"
                                "| Cash | 110 | 100 |\n"
                            ),
                        }
                    ],
                    "qa_pairs": [],
                }
            )
            staged = store.create_import("bs.pdf", b"%PDF", doc)
            store.review(staged["id"], "approve", "reviewer-1", "Learn this standard")

            cat_path = prompts_dir / "cooking" / "png-group.txt"
            original = cat_path.read_text(encoding="utf-8")
            self.assertIn("- tables:", original)

            # Corrupt/age the learned block and add a manual note outside markers
            start_idx = original.index(_LEARNED_START)
            end_idx = original.index(_LEARNED_END) + len(_LEARNED_END)
            stale = (
                original[:start_idx].replace(
                    "[SYSTEM]\n", "[SYSTEM]\nKeep manual note.\n", 1
                )
                + f"{_LEARNED_START}\nStale guidance.\n{_LEARNED_END}"
                + original[end_idx:]
            )
            cat_path.write_text(stale, encoding="utf-8")

            updated = store.sync_missing_category_prompts()
            self.assertIn(cat_path.resolve(), [p.resolve() for p in updated])
            refreshed = cat_path.read_text(encoding="utf-8")
            self.assertIn("Keep manual note.", refreshed)
            self.assertNotIn("Stale guidance.", refreshed)
            self.assertIn("- tables:", refreshed)
            self.assertIn("- Reference table format", refreshed)


class LargePdfChunkingTests(unittest.TestCase):
    @staticmethod
    def _make_pdf(num_pages: int) -> bytes:
        import io
        from pypdf import PdfWriter

        writer = PdfWriter()
        for _ in range(num_pages):
            writer.add_blank_page(width=200, height=200)
        buf = io.BytesIO()
        writer.write(buf)
        return buf.getvalue()

    def test_split_pdf_chunks_batches_large_pdfs_and_skips_small(self):
        from src.agent.ingestion.ocr import _split_pdf_chunks

        small_pdf = self._make_pdf(3)
        self.assertIsNone(_split_pdf_chunks(small_pdf))

        large_pdf = self._make_pdf(12)
        chunks = _split_pdf_chunks(large_pdf)
        self.assertIsNotNone(chunks)
        ranges = [(start, end) for start, end, _ in chunks]
        self.assertEqual(ranges, [(1, 5), (6, 10), (11, 12)])
        self.assertTrue(all(data.startswith(b"%PDF") for _, _, data in chunks))

    def test_extract_dataset_document_chunks_merges_and_skips_empty_chunk(self):
        from src.agent.ingestion.ocr import extract_dataset_document

        pdf_bytes = self._make_pdf(12)

        def _fake_complete(**kwargs):
            user_parts = kwargs["messages"][1]["content"]
            header = user_parts[0]["text"]
            if "pages 1-5 of 12" in header:
                payload = {
                    "record_key": "PNG_2025",
                    "title": "Annual Report 2025",
                    "category": "png-finance-2025",
                    "effective_date": "2025-12-31",
                    "summary": "Consolidated financial statements.",
                    "sections": [
                        {"heading": "Balance Sheet", "content": "Part 1 rows."},
                        {"heading": "Income Statement", "content": "Revenue 100."},
                    ],
                    "qa_pairs": [{"question": "Q1?", "answer": "A1"}],
                }
            elif "pages 6-10 of 12" in header:
                payload = {
                    "record_key": "annual_report",
                    "title": "Annual Report 2025",
                    "category": "png-finance-2025",
                    "effective_date": None,
                    "summary": "",
                    "sections": [],
                    "qa_pairs": [],
                }
            else:
                payload = {
                    "record_key": "annual_report",
                    "title": "Annual Report 2025",
                    "category": "png-finance-2025",
                    "effective_date": None,
                    "summary": "",
                    "sections": [
                        {"heading": "Income Statement", "content": "Net profit 40."},
                        {"heading": "Cash Flow", "content": "Operating cash 55."},
                    ],
                    "qa_pairs": [
                        {"question": "Q1?", "answer": "A1"},
                        {"question": "Q2?", "answer": "A2"},
                    ],
                }
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content=json.dumps(payload)),
                    )
                ]
            )

        gateway = Mock()
        gateway.complete.side_effect = _fake_complete
        merged = extract_dataset_document(
            gateway,
            "annual_report.pdf",
            "application/pdf",
            pdf_bytes,
            "png-finance-2025",
        )
        self.assertEqual(merged.record_key, "PNG_2025")
        self.assertEqual(merged.effective_date, "2025-12-31")
        self.assertEqual(merged.category, "png-finance-2025")
        self.assertEqual(
            [s.heading for s in merged.sections],
            ["Balance Sheet", "Income Statement", "Cash Flow"],
        )
        self.assertEqual(
            merged.sections[1].content, "Revenue 100.\n\nNet profit 40."
        )
        self.assertEqual(
            [(q.question, q.answer) for q in merged.qa_pairs],
            [("Q1?", "A1"), ("Q2?", "A2")],
        )

    def test_extract_uploaded_files_reports_timeout_distinctly(self):
        import requests
        from src.frontend.components.upload import _extract_uploaded_files

        class _FakeFile:
            name = "big.pdf"
            type = "application/pdf"

            def getvalue(self):
                return b"%PDF-1.4 fake"

        class _FakeSlot:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def container(self):
                return self

            def empty(self):
                return self

            def markdown(self, *args, **kwargs):
                return None

        with patch(
            "src.frontend.components.upload.requests.post",
            side_effect=requests.ReadTimeout("timed out"),
        ):
            timeout_results = _extract_uploaded_files(
                [_FakeFile()], "png-finance-2025", _FakeSlot()
            )
        self.assertIn("timed out", timeout_results[0]["error"].lower())

        with patch(
            "src.frontend.components.upload.requests.post",
            side_effect=requests.ConnectionError("refused"),
        ):
            conn_results = _extract_uploaded_files(
                [_FakeFile()], "png-finance-2025", _FakeSlot()
            )
        self.assertEqual(
            conn_results[0]["error"],
            "Unable to reach the dataset import service.",
        )

    def test_chat_query_worker_uses_higher_timeout_and_friendly_message(self):
        import threading
        import requests
        from src.frontend.components import chat as chat_component

        req_entry = {
            "cancelled": threading.Event(),
            "complete": threading.Event(),
            "data": None,
            "error": None,
        }
        store = {"req-1": req_entry}
        with patch.object(chat_component, "request_store", return_value=store), patch(
            "src.frontend.components.chat.requests.post",
            side_effect=requests.exceptions.ReadTimeout("read timed out"),
        ) as post_mock:
            chat_component._request_worker("req-1", "Xem báo cáo", "png-finance-2025")

        self.assertGreaterEqual(post_mock.call_args.kwargs["timeout"], 180)
        self.assertTrue(req_entry["complete"].is_set())
        self.assertIn("timed out", req_entry["error"].lower())
        self.assertNotIn("HTTPConnectionPool", req_entry["error"])


if __name__ == "__main__":
    unittest.main()
