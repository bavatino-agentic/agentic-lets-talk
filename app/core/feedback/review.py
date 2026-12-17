"""Persist low-confidence reviews and turn corrections into evaluation cases."""

import datetime
import json
from pathlib import Path


def _append_jsonl(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(entry) + "\n")


def queue_for_review(path: Path, question: str, result: dict, threshold: float = 0.70) -> bool:
    if result["confidence"] >= threshold:
        return False
    _append_jsonl(
        path,
        {
            "question": question,
            "draft": result["answer"],
            "sources": result["sources"],
            "confidence": result["confidence"],
            "reviewed": False,
            "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
        },
    )
    return True


def save_feedback(
    path: Path,
    question: str,
    draft: str,
    decision: str,
    correction: str = "",
) -> None:
    if decision not in {"approve", "edit", "reject"}:
        raise ValueError("decision must be approve, edit, or reject")
    _append_jsonl(
        path,
        {
            "question": question,
            "draft": draft,
            "decision": decision,
            "correction": correction,
            "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
        },
    )


def feedback_to_golden(path: Path) -> list[dict]:
    if not path.exists():
        return []
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry["decision"] in {"edit", "reject"} and entry["correction"]:
            cases.append(
                {
                    "question": entry["question"],
                    "answer_contains": [entry["correction"][:60]],
                    "relevant_doc": "human_correction",
                    "note": f'Added from feedback {entry["timestamp"][:10]}',
                }
            )
    return cases
