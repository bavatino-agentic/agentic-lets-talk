"""Versioned and category-learned prompt loading."""

from collections import Counter
import os
from pathlib import Path
import re
import unicodedata

from src.agent.settings import PROMPTS_DIR, PROMPT_VERSION

_SECTION_HEADER_PATTERN = re.compile(r"(?m)^\[([A-Z_]+)\]\s*$")
_SAFE_CATEGORY_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_LEARNED_START = "<!-- LEARNED_CATEGORY_GUIDANCE_START -->"
_LEARNED_END = "<!-- LEARNED_CATEGORY_GUIDANCE_END -->"
_LEARNED_BLOCK_PATTERN = re.compile(
    rf"\s*{re.escape(_LEARNED_START)}.*?{re.escape(_LEARNED_END)}\s*",
    flags=re.DOTALL,
)
_RECORD_PREFIX_PATTERN = re.compile(r"^([^\W\d_](?:[^\W\d_]|[\s_-])*?)\s*(\d+)$")
_NUMBERED_HEADING_PATTERN = re.compile(r"^\d+(?:\.\d+)*[.)]?\s+")
_ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_MONTH_PATTERN = re.compile(r"^\d{4}-\d{2}$")
_TEMPLATE_DIRECTIVE_PATTERN = re.compile(
    r"(?:\b(?:learn|apply|follow(?:ing)?|use|keep|reuse|match|mirror|copy|update)\b"
    r".*\b(?:standard|template|format|structure|style|layout|pattern|convention|table)\b"
    r"|(?:học|áp\s+dụng|theo|giữ).*(?:chuẩn|mẫu|định\s+dạng|cấu\s+trúc|bảng))",
    flags=re.IGNORECASE,
)
_TABLE_SEP_CELL_PATTERN = re.compile(r"^:?-{3,}:?$")
_MAX_REVIEWER_INSTRUCTIONS = 10
_MAX_INSTRUCTION_CHARS = 500


def _split_pipe_cells(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|") and stripped.endswith("|") and len(stripped) >= 2:
        stripped = stripped[1:-1]
    elif stripped.startswith("|"):
        stripped = stripped[1:]
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", stripped)]


def _is_table_separator_line(line: str) -> bool:
    if "|" not in line:
        return False
    cells = _split_pipe_cells(line)
    return len(cells) >= 2 and all(
        _TABLE_SEP_CELL_PATTERN.fullmatch(cell) for cell in cells
    )


def _format_table_row(cells: list[str], col_count: int) -> str:
    padded = [_sanitize_instruction(c) for c in cells[:col_count]]
    if len(padded) < col_count:
        padded.extend([""] * (col_count - len(padded)))
    row = "| " + " | ".join(padded) + " |"
    return row if len(row) <= 240 else row[:237].rstrip() + " |"


def _extract_document_tables(document: dict) -> list[tuple[list[str], list[list[str]]]]:
    tables: list[tuple[list[str], list[list[str]]]] = []
    for sec in document.get("sections") or []:
        if not isinstance(sec, dict):
            continue
        content = str(sec.get("content") or "")
        if "|" not in content:
            continue
        lines = content.splitlines()
        i = 0
        while i < len(lines) - 1:
            header_line = lines[i]
            sep_line = lines[i + 1]
            if "|" in header_line and _is_table_separator_line(sep_line):
                header_cells = _split_pipe_cells(header_line)
                sep_cells = _split_pipe_cells(sep_line)
                if len(header_cells) >= 2 and len(header_cells) == len(sep_cells):
                    data_rows: list[list[str]] = []
                    j = i + 2
                    while j < len(lines):
                        row_line = lines[j].strip()
                        if not row_line or "|" not in row_line:
                            break
                        if _is_table_separator_line(row_line):
                            j += 1
                            continue
                        data_rows.append(_split_pipe_cells(row_line))
                        j += 1
                    tables.append((header_cells, data_rows))
                    i = j
                    continue
            i += 1
    return tables


def _extract_reference_table_excerpt(document: dict) -> list[str]:
    tables = _extract_document_tables(document)
    if not tables:
        return []
    header_cells, data_rows = tables[0]
    col_count = len(header_cells)
    exact_rows = [row for row in data_rows if len(row) == col_count]
    chosen: list[list[str]] = []
    if len(exact_rows) >= 2:
        populated = [row for row in exact_rows if all(cell.strip() for cell in row)]
        with_empty = [row for row in exact_rows if any(not cell.strip() for cell in row)]
        for row in populated[:2]:
            chosen.append(row)
        if with_empty:
            chosen.append(with_empty[0])
        elif len(populated) > 2:
            chosen.append(populated[2])
        if len(chosen) < 2:
            for row in exact_rows:
                if row not in chosen:
                    chosen.append(row)
                if len(chosen) >= 3:
                    break
    else:
        chosen = data_rows[:2]
    excerpt = [
        _format_table_row(header_cells, col_count),
        _format_table_row(["---"] * col_count, col_count),
    ]
    for row in chosen[:3]:
        excerpt.append(_format_table_row(row, col_count))
    return excerpt


def _sanitize_instruction(text: str) -> str:
    cleaned = unicodedata.normalize("NFC", text or "")
    cleaned = cleaned.replace("<!--", "").replace("-->", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > _MAX_INSTRUCTION_CHARS:
        cleaned = cleaned[:_MAX_INSTRUCTION_CHARS].rstrip()
    return cleaned


def _format_reference_template(document: dict) -> list[str]:
    lines: list[str] = []
    record_key = _sanitize_instruction(str(document.get("record_key") or ""))
    title = _sanitize_instruction(str(document.get("title") or ""))
    effective_date = _sanitize_instruction(str(document.get("effective_date") or ""))
    if record_key:
        lines.append(f'- Reference record_key style: "{record_key}"')
    if title:
        lines.append(f'- Reference title style: "{title}"')
    if effective_date:
        lines.append(f'- Reference effective_date style: "{effective_date}"')
    headings = [
        _sanitize_instruction(str(sec.get("heading") or ""))
        for sec in (document.get("sections") or [])
        if isinstance(sec, dict) and _sanitize_instruction(str(sec.get("heading") or ""))
    ]
    if headings:
        quoted = ", ".join(f'"{h}"' for h in headings[:15])
        lines.append(f"- Reference section order/headings: {quoted}")
    summary = _sanitize_instruction(str(document.get("summary") or ""))
    lines.append(
        "- Reference summary: Include a concise factual summary."
        if summary
        else '- Reference summary: Leave as "" when no overview summary is present.'
    )
    qa_pairs = [
        q for q in (document.get("qa_pairs") or []) if isinstance(q, dict)
    ]
    lines.append(
        "- Reference qa_pairs: Extract printed questions and answers/choices verbatim."
        if qa_pairs
        else "- Reference qa_pairs: Keep as [] unless the document contains printed questions."
    )
    table_lines = _extract_reference_table_excerpt(document)
    if table_lines:
        lines.append(
            "- Reference table format (format every table as a valid GFM Markdown table "
            "with leading/trailing `|`, a `| --- |` separator row, one row per line, "
            "and exact column count using `| |` for empty cells):"
        )
        for tline in table_lines:
            lines.append(f"  {tline}")
    return lines


def load_prompts(version: str | None = None) -> tuple[str, str]:
    prompt_dir = PROMPTS_DIR / version if version else PROMPTS_DIR
    system = (prompt_dir / "system.txt").read_text(encoding="utf-8")
    user_template = (prompt_dir / "user_template.txt").read_text(encoding="utf-8")
    return system, user_template


def _parse_extraction_prompt(raw: str, prompt_path: Path) -> tuple[str, str, str]:
    matches = list(_SECTION_HEADER_PATTERN.finditer(raw))
    sections: dict[str, str] = {}
    for index, match in enumerate(matches):
        name = match.group(1)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        sections[name] = raw[start:end].strip()

    required = ("SYSTEM", "USER", "RETRY")
    missing = [name for name in required if not sections.get(name)]
    if missing:
        raise ValueError(
            f"Extraction prompt {prompt_path} is missing required section(s): "
            f"{', '.join(missing)}"
        )
    return sections["SYSTEM"], sections["USER"], sections["RETRY"]


def category_extraction_prompt_path(
    category: str | None,
    prompts_dir: Path = PROMPTS_DIR,
    version: str = PROMPT_VERSION,
) -> Path | None:
    slug = (category or "").strip().casefold()
    if not slug or not _SAFE_CATEGORY_PATTERN.fullmatch(slug):
        return None
    if slug == "extraction":
        return None
    version_dir = (Path(prompts_dir) / version).resolve()
    candidate = (version_dir / f"{slug}.txt").resolve()
    if candidate.parent != version_dir:
        return None
    return candidate


def _base_extraction_prompt_path(
    version: str = PROMPT_VERSION, prompts_dir: Path = PROMPTS_DIR
) -> Path:
    for candidate in (
        Path(prompts_dir) / "extraction.txt",
        PROMPTS_DIR / "extraction.txt",
        Path(prompts_dir) / version / "extraction.txt",
        PROMPTS_DIR / version / "extraction.txt",
    ):
        if candidate.is_file():
            return candidate
    return Path(prompts_dir) / "extraction.txt"


def load_extraction_prompt(
    version: str = PROMPT_VERSION,
    category: str | None = None,
    prompts_dir: Path = PROMPTS_DIR,
) -> tuple[str, str, str]:
    if category:
        cat_path = category_extraction_prompt_path(
            category, prompts_dir=prompts_dir, version=version
        )
        if cat_path is not None and cat_path.is_file():
            try:
                raw = cat_path.read_text(encoding="utf-8")
                return _parse_extraction_prompt(raw, cat_path)
            except (OSError, ValueError):
                pass
    prompt_path = _base_extraction_prompt_path(version=version, prompts_dir=prompts_dir)
    raw = prompt_path.read_text(encoding="utf-8")
    return _parse_extraction_prompt(raw, prompt_path)


def build_category_guidance(
    category: str,
    approved_records: list[dict],
    reviewer_instructions: list[dict] | None = None,
) -> str:
    """Summarize structural extraction conventions from approved records."""
    count = len(approved_records)
    lines = [
        f'Category-specific conventions learned from {count} approved "{category}" record(s):'
    ]

    # record_key conventions
    record_keys = [
        str(rec.get("record_key") or "").strip()
        for rec in approved_records
        if str(rec.get("record_key") or "").strip()
    ]
    if record_keys:
        prefix_counts: Counter[str] = Counter()
        for key in record_keys:
            match = _RECORD_PREFIX_PATTERN.match(key)
            if match:
                prefix_counts[match.group(1).strip()] += 1
        examples = ", ".join(f'"{k}"' for k in list(dict.fromkeys(record_keys))[:5])
        if prefix_counts:
            top_prefix, top_count = prefix_counts.most_common(1)[0]
            if top_count >= 2:
                lines.append(
                    f'- record_key: Follow the "{top_prefix} <number>" convention when the document specifies one (examples: {examples}).'
                )
            else:
                lines.append(
                    f"- record_key: Preserve the document identifier (examples: {examples})."
                )
        else:
            lines.append(
                f"- record_key: Preserve the document identifier (examples: {examples})."
            )

    # effective_date format
    dates = [
        str(rec.get("effective_date") or "").strip()
        for rec in approved_records
        if str(rec.get("effective_date") or "").strip()
    ]
    if not dates:
        lines.append("- effective_date: Set to null when no effective date is printed.")
    elif all(_ISO_DATE_PATTERN.fullmatch(d) for d in dates):
        lines.append("- effective_date: Use YYYY-MM-DD when printed, otherwise null.")
    elif all(_ISO_MONTH_PATTERN.fullmatch(d) for d in dates):
        lines.append("- effective_date: Use YYYY-MM when printed, otherwise null.")
    else:
        lines.append(
            f"- effective_date: Follow approved date style (examples: {', '.join(list(dict.fromkeys(dates))[:3])})."
        )

    # summary convention
    summaries = [str(rec.get("summary") or "").strip() for rec in approved_records]
    non_empty_summaries = [s for s in summaries if s]
    if non_empty_summaries:
        lengths = [len(s) for s in non_empty_summaries]
        min_len, max_len = min(lengths), max(lengths)
        lines.append(
            f"- summary: Include a concise factual summary (approved records typically ~{min_len}-{max_len} characters)."
        )
    else:
        lines.append('- summary: Leave as "" when the document has no overview summary.')

    # sections convention
    section_counts: list[int] = []
    heading_counter: Counter[str] = Counter()
    all_headings: list[str] = []
    numbered_headings = 0
    total_headings = 0
    for rec in approved_records:
        secs = [s for s in (rec.get("sections") or []) if isinstance(s, dict)]
        section_counts.append(len(secs))
        for sec in secs:
            heading = str(sec.get("heading") or "").strip()
            if not heading:
                continue
            total_headings += 1
            if _NUMBERED_HEADING_PATTERN.match(heading):
                numbered_headings += 1
            heading_counter[heading] += 1
            if heading not in all_headings:
                all_headings.append(heading)

    if section_counts:
        min_sec, max_sec = min(section_counts), max(section_counts)
        sec_parts = [f"typical count {min_sec}-{max_sec} section(s)"]
        if total_headings and numbered_headings / total_headings >= 0.4:
            sec_parts.append("preserve numbered section headings")
        recurring = [h for h, c in heading_counter.most_common() if c >= 2]
        sample_headings = (recurring + [h for h in all_headings if h not in recurring])[:8]
        if sample_headings:
            quoted = ", ".join(f'"{h}"' for h in sample_headings)
            sec_parts.append(f"representative headings: {quoted}")
        lines.append(f"- sections: {'; '.join(sec_parts)}.")

    # tables convention
    table_headers: list[str] = []
    for rec in approved_records:
        for header_cells, _ in _extract_document_tables(rec):
            formatted_header = _format_table_row(header_cells, len(header_cells))
            if formatted_header not in table_headers:
                table_headers.append(formatted_header)
    if table_headers:
        headers_str = "; ".join(f"`{h}`" for h in table_headers[:2])
        lines.append(
            "- tables: Format tabular data as valid GitHub-Flavored Markdown tables "
            "with leading/trailing `|`, a `| --- |` separator row, one row per line, "
            f"and exact column count (use `| |` for empty cells; representative header: {headers_str})."
        )

    # qa_pairs convention
    qa_lists = [
        [q for q in (rec.get("qa_pairs") or []) if isinstance(q, dict)]
        for rec in approved_records
    ]
    non_empty_qa = [q for q in qa_lists if q]
    if not non_empty_qa:
        lines.append(
            "- qa_pairs: Keep as [] unless the document explicitly contains printed questions."
        )
    else:
        has_answers = sum(
            1 for qlist in non_empty_qa for q in qlist if str(q.get("answer") or "").strip()
        )
        total_qa = sum(len(qlist) for qlist in non_empty_qa)
        if has_answers == 0:
            lines.append(
                '- qa_pairs: Extract printed questions with answer set to "" when no printed answers/choices exist.'
            )
        elif has_answers == total_qa:
            lines.append(
                "- qa_pairs: Extract every printed question together with its printed answer/choices (one choice per line)."
            )
        else:
            lines.append(
                '- qa_pairs: Extract printed questions with printed answers/choices (one choice per line), or "" for open-ended questions.'
            )

    if reviewer_instructions:
        deduped_reversed: list[tuple[str, dict]] = []
        seen_instructions: set[str] = set()
        for entry in reversed(reviewer_instructions):
            if not isinstance(entry, dict):
                continue
            sanitized = _sanitize_instruction(str(entry.get("instruction") or ""))
            if not sanitized:
                continue
            key = sanitized.casefold()
            if key in seen_instructions:
                continue
            seen_instructions.add(key)
            doc = entry.get("document") if isinstance(entry.get("document"), dict) else {}
            deduped_reversed.append((sanitized, doc))
            if len(deduped_reversed) >= _MAX_REVIEWER_INSTRUCTIONS:
                break

        if deduped_reversed:
            ordered = list(reversed(deduped_reversed))
            lines.append("")
            lines.append(
                f'Reviewer-approved learning instructions for future "{category}" extractions:'
            )
            for instruction, doc in ordered:
                rec_key = _sanitize_instruction(str(doc.get("record_key") or ""))
                rec_title = _sanitize_instruction(str(doc.get("title") or ""))
                if rec_key and rec_title:
                    ctx = f'Record "{rec_key}" — "{rec_title}"'
                elif rec_key or rec_title:
                    ctx = f'Record "{rec_key or rec_title}"'
                else:
                    ctx = "Approved record"
                lines.append(f"- [{ctx}]: {instruction}")

            template_doc: dict | None = None
            for instruction, doc in reversed(ordered):
                if doc and _TEMPLATE_DIRECTIVE_PATTERN.search(instruction):
                    template_doc = doc
                    break
            if template_doc:
                template_lines = _format_reference_template(template_doc)
                if template_lines:
                    lines.append("")
                    lines.append(
                        "Approved reference template to apply when source content matches (never invent missing facts):"
                    )
                    lines.extend(template_lines)

    return "\n".join(lines)


def _inject_learned_block(prompt_text: str, learned_block: str) -> str:
    if _LEARNED_START in prompt_text and _LEARNED_END in prompt_text:
        return _LEARNED_BLOCK_PATTERN.sub(
            f"\n\n{learned_block}\n\n", prompt_text, count=1
        ).strip() + "\n"

    retry_match = re.search(r"(?m)^\[RETRY\]\s*$", prompt_text)
    if retry_match:
        before = prompt_text[: retry_match.start()].rstrip()
        after = prompt_text[retry_match.start() :].lstrip()
        return f"{before}\n\n{learned_block}\n\n{after}\n"

    return f"{prompt_text.rstrip()}\n\n{learned_block}\n"


def upsert_category_extraction_prompt(
    category: str,
    approved_records: list[dict],
    prompts_dir: Path = PROMPTS_DIR,
    base_version: str = PROMPT_VERSION,
    reviewer_instructions: list[dict] | None = None,
) -> Path | None:
    """Create or update data/prompts/<base_version>/<category>.txt from approved records."""
    if not approved_records:
        return None
    target = category_extraction_prompt_path(
        category, prompts_dir=prompts_dir, version=base_version
    )
    if target is None:
        return None

    slug = (category or "").strip().casefold()
    guidance = build_category_guidance(
        slug, approved_records, reviewer_instructions=reviewer_instructions
    )
    learned_block = f"{_LEARNED_START}\n{guidance}\n{_LEARNED_END}"

    if target.is_file():
        base_text = target.read_text(encoding="utf-8")
    else:
        base_path = _base_extraction_prompt_path(
            version=base_version, prompts_dir=prompts_dir
        )
        base_text = base_path.read_text(encoding="utf-8")

    updated_text = _inject_learned_block(base_text, learned_block)
    _parse_extraction_prompt(updated_text, target)

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".txt.tmp")
    tmp_path.write_text(updated_text, encoding="utf-8")
    os.replace(tmp_path, target)
    return target
