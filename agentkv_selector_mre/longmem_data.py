from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


LONG_MEMORY_PREAMBLE = (
    "You are the LLM inside a long-running AgentHarness memory system.\n"
    "The harness has stored prior conversations, tool observations, and working notes as memory entries.\n"
    "AgentKV selected which memory entries are active for this query.\n"
    "Answer the current user question using only visible active memory.\n"
    "The answer may require linking multiple sessions, dates, pronouns, preferences, or updated facts.\n"
    "Infer from the relevant memory even if the wording differs from the question.\n"
    "Return only the shortest correct answer span or concise preference answer.\n"
    "Answer 'unknown' only when there is no relevant evidence in the visible memory.\n"
    "Do not output JSON, evidence, citations, explanation, or the question.\n"
)


@dataclass
class TraceSegment:
    segment_id: str
    role: str
    segment_type: str
    text: str
    workflow_role: str = "memory_state"
    always_resident: bool = False
    tags: list[str] = field(default_factory=list)


@dataclass
class MemoryEntry:
    entry_id: str
    role: str
    entry_type: str
    text: str
    session_id: str = ""
    turn_index: int = 0
    always_resident: bool = False
    tags: list[str] = field(default_factory=list)


@dataclass
class LongMemoryExample:
    example_id: str
    question: str
    answers: list[str]
    entries: list[MemoryEntry]
    answer_session_ids: list[str] = field(default_factory=list)
    category: str = ""
    source: str = ""
    question_date: str = ""


class MemoryStore:
    def __init__(self, example: LongMemoryExample):
        self.example = example
        self.entries: list[MemoryEntry] = []

    def append(self, entry: MemoryEntry) -> None:
        self.entries.append(entry)

    def to_segments(self) -> list[TraceSegment]:
        segments: list[TraceSegment] = []
        for entry in self.entries:
            workflow_role = "memory_state"
            if entry.entry_type in {"current_input", "answer_request", "system"}:
                workflow_role = "goal_state"
            elif entry.entry_type in {"tool_observation", "tool_action"}:
                workflow_role = "tool_state"
            segment = TraceSegment(
                segment_id=entry.entry_id,
                role=entry.role,
                segment_type=entry.entry_type,
                text=entry.text,
                workflow_role=workflow_role,
                always_resident=entry.always_resident,
                tags=list(entry.tags),
            )
            setattr(segment, "session_id", entry.session_id)
            setattr(segment, "turn_index", entry.turn_index)
            segments.append(segment)
        return segments


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _token_f1(gold: str, pred: str) -> float:
    gold_tokens = _normalize(gold).split()
    pred_tokens = _normalize(pred).split()
    if not gold_tokens or not pred_tokens:
        return 0.0
    counts = Counter(pred_tokens)
    overlap = 0
    for token in gold_tokens:
        if counts[token] > 0:
            overlap += 1
            counts[token] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def _extract_prediction(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    json_match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if json_match:
        try:
            payload = json.loads(json_match.group(0))
            answer = payload.get("answer")
            if answer is not None:
                return str(answer).strip(" \t\r\n:;,.[]")
        except Exception:
            pass
    answer_match = re.search(r'"answer"\s*:\s*"([^"]*)', text, flags=re.DOTALL)
    if answer_match:
        return answer_match.group(1).strip(" \t\r\n:;,.[]")
    cut_points = []
    for marker in (
        "\n\n",
        "\n[mem_",
        "\n[session_",
        "\n[page_",
        "\n[block_",
        "<|im_end|>",
        "Final answer:",
    ):
        index = text.find(marker)
        if index > 0:
            cut_points.append(index)
    if cut_points:
        text = text[: min(cut_points)]
    return text.strip(" \t\r\n:;,.[]")


def _score(answers: list[str], prediction: str) -> dict[str, float | bool | str]:
    pred_norm = _normalize(prediction)
    if not pred_norm:
        return {
            "success": False,
            "token_f1": 0.0,
            "string_similarity": 0.0,
            "abstention_gold": False,
            "abstained": False,
            "score_mode": "token_f1",
        }
    abstention_markers = (
        "unknown",
        "unanswerable",
        "not enough",
        "insufficient",
        "information provided is not enough",
        "cannot determine",
        "not mentioned",
        "not specified",
    )
    abstention_gold = any(
        any(marker in _normalize(answer) for marker in abstention_markers)
        for answer in answers
    )
    if abstention_gold:
        abstain = any(marker in pred_norm for marker in abstention_markers) or pred_norm in {"i don t know", "dont know"}
        return {
            "success": bool(abstain),
            "token_f1": 1.0 if abstain else 0.0,
            "string_similarity": 1.0 if abstain else 0.0,
            "abstention_gold": True,
            "abstained": bool(abstain),
            "score_mode": "abstention_exact",
        }
    best_f1 = 0.0
    best_sim = 0.0
    for answer in answers:
        gold_norm = _normalize(answer)
        if not gold_norm:
            continue
        best_f1 = max(best_f1, _token_f1(answer, prediction))
        best_sim = max(best_sim, SequenceMatcher(a=gold_norm, b=pred_norm).ratio())
    return {
        "success": best_f1 >= 0.999,
        "token_f1": best_f1,
        "string_similarity": best_sim,
        "abstention_gold": False,
        "abstained": False,
        "score_mode": "token_f1",
    }


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _text_from_message(message: Any) -> tuple[str, str, str, bool]:
    if isinstance(message, str):
        return "unknown", "message", message, False
    if not isinstance(message, dict):
        return "unknown", "message", str(message), False
    role = str(
        message.get("role")
        or message.get("speaker")
        or message.get("author")
        or message.get("from")
        or "unknown"
    )
    entry_type = str(message.get("type") or message.get("entry_type") or "message")
    text = (
        message.get("content")
        or message.get("text")
        or message.get("utterance")
        or message.get("message")
        or message.get("observation")
        or message.get("value")
        or ""
    )
    if isinstance(text, (list, dict)):
        text = json.dumps(text, ensure_ascii=False)
    has_answer = bool(message.get("has_answer") or message.get("is_answer") or message.get("contains_answer"))
    return role, entry_type, str(text), has_answer


def _iter_session_messages(record: dict[str, Any]) -> list[tuple[str, int, str, str, str, bool]]:
    candidates = []
    candidate_key = ""
    for key in (
        "sessions",
        "conversation",
        "conversations",
        "messages",
        "history",
        "chat_history",
        "haystack_sessions",
        "haystack",
        "memory_store",
    ):
        if key in record:
            candidates = _as_list(record.get(key))
            candidate_key = key
            break
    if not candidates:
        context = record.get("context") or record.get("memory") or record.get("memories") or record.get("document")
        if isinstance(context, str):
            return [("session_000", 0, "memory", "memory_chunk", context, False)]
        if context is not None:
            candidates = _as_list(context)

    rows: list[tuple[str, int, str, str, str, bool]] = []
    haystack_dates = [str(item) for item in _as_list(record.get("haystack_dates"))]
    haystack_session_ids = [str(item) for item in _as_list(record.get("haystack_session_ids"))]
    for session_index, session in enumerate(candidates):
        session_id = f"session_{session_index:03d}"
        session_date = haystack_dates[session_index] if session_index < len(haystack_dates) else ""
        if candidate_key == "haystack_sessions" and session_index < len(haystack_session_ids):
            session_id = haystack_session_ids[session_index]
        messages = session
        if isinstance(session, dict):
            session_id = str(session.get("session_id") or session.get("id") or session.get("date") or session_id)
            session_date = str(session.get("date") or session.get("timestamp") or session_date)
            messages = (
                session.get("messages")
                or session.get("turns")
                or session.get("conversation")
                or session.get("events")
                or session.get("history")
                or session.get("content")
                or session.get("text")
            )
        if session_date:
            rows.append((session_id, -1, "metadata", "session_metadata", f"Session date: {session_date}", False))
        for turn_index, message in enumerate(_as_list(messages)):
            role, entry_type, text, has_answer = _text_from_message(message)
            text = re.sub(r"\s+", " ", text).strip()
            if text:
                rows.append((session_id, turn_index, role, entry_type, text, has_answer))
    return rows


def _answers_from_record(record: dict[str, Any]) -> list[str]:
    for key in ("answers", "answer", "gold", "gold_answer", "target", "response"):
        if key in record and record.get(key) is not None:
            answers = [str(value) for value in _as_list(record.get(key)) if str(value).strip()]
            if answers:
                return answers
    return ["unknown"]


def _question_from_record(record: dict[str, Any]) -> str:
    for key in ("question", "query", "input", "prompt"):
        if key in record and record.get(key) is not None:
            return str(record.get(key)).strip()
    return ""


def _flatten_records(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        for key in ("data", "examples", "items", "rows"):
            if isinstance(raw.get(key), list):
                return [item for item in raw[key] if isinstance(item, dict)]
        return [raw]
    return []


def _load_raw_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows = []
        try:
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        rows.extend(_flatten_records(json.loads(line)))
            return rows
        except json.JSONDecodeError:
            text = path.read_text(encoding="utf-8")
            decoder = json.JSONDecoder()
            index = 0
            while index < len(text):
                while index < len(text) and text[index].isspace():
                    index += 1
                if index >= len(text):
                    break
                payload, index = decoder.raw_decode(text, index)
                rows.extend(_flatten_records(payload))
            return rows
    return _flatten_records(json.loads(path.read_text(encoding="utf-8")))


def _expand_qa_records(record: dict[str, Any]) -> list[dict[str, Any]]:
    qa_key = None
    qa_list = None
    for key in ("qas", "qa", "queries", "questions", "question_answer_pairs"):
        if isinstance(record.get(key), list):
            qa_key = key
            qa_list = record[key]
            break
    if not qa_list:
        return [record]
    expanded = []
    for index, qa in enumerate(qa_list):
        if not isinstance(qa, dict):
            continue
        item = dict(record)
        if qa_key is not None:
            item.pop(qa_key, None)
        item.update(qa)
        item["_qa_index"] = index
        expanded.append(item)
    return expanded or [record]


def _chunk_messages(
    messages: list[tuple[str, int, str, str, str, bool]],
    *,
    max_entry_chars: int,
    turns_per_block: int,
) -> list[MemoryEntry]:
    def split_page_text(body: str) -> list[str]:
        body = body.strip()
        if not body:
            return []
        if max_entry_chars <= 0 or len(body) <= max_entry_chars:
            return [body]
        pages: list[str] = []
        current: list[str] = []
        current_len = 0
        for line in body.splitlines():
            line = line.strip()
            if not line:
                continue
            extra = len(line) + (1 if current else 0)
            if current and current_len + extra > max_entry_chars:
                pages.append("\n".join(current).strip())
                current = [line]
                current_len = len(line)
            else:
                current.append(line)
                current_len += extra
        if current:
            pages.append("\n".join(current).strip())
        return [page for page in pages if page]

    entries: list[MemoryEntry] = []
    turns_per_block = max(1, turns_per_block)
    grouped: dict[str, list[tuple[int, str, str, str, bool]]] = {}
    for session_id, turn_index, role, entry_type, text, has_answer in messages:
        grouped.setdefault(session_id, []).append((turn_index, role, entry_type, text, has_answer))
    for session_index, (session_id, rows) in enumerate(grouped.items()):
        rows.sort(key=lambda item: item[0])
        for block_index in range(0, len(rows), turns_per_block):
            chunk = rows[block_index : block_index + turns_per_block]
            parts = []
            roles = []
            types = []
            for turn_index, role, entry_type, text, _has_answer in chunk:
                roles.append(role)
                types.append(entry_type)
                parts.append(f"{role}: {text}")
            body = "\n".join(parts)
            entry_type = "session_memory"
            if any("tool" in item for item in types):
                entry_type = "tool_observation"
            elif all(str(role).lower() in {"assistant", "bot", "agent"} for role in roles):
                entry_type = "assistant_message"
            elif all(str(role).lower() in {"user", "human"} for role in roles):
                entry_type = "user_message"
            for page_index, page_text in enumerate(split_page_text(body)):
                entries.append(
                    MemoryEntry(
                        entry_id=(
                            f"session_{session_index:03d}_block_{block_index // turns_per_block:03d}"
                            f"_page_{page_index:03d}"
                        ),
                        role="memory",
                        entry_type=entry_type,
                        text=page_text,
                        session_id=session_id,
                        turn_index=chunk[0][0],
                        tags=["long_memory", "memory_page"],
                    )
                )
    return entries


def _read_examples(
    data_path: Path,
    *,
    max_samples: int,
    seed: int,
    max_entry_chars: int,
    turns_per_block: int,
    min_memory_entries: int,
    max_memory_entries: int = 0,
) -> list[LongMemoryExample]:
    records = []
    for record in _load_raw_records(data_path):
        records.extend(_expand_qa_records(record))
    examples: list[LongMemoryExample] = []
    for index, record in enumerate(records):
        question = _question_from_record(record)
        if not question:
            continue
        messages = _iter_session_messages(record)
        if not messages:
            continue
        entries = _chunk_messages(messages, max_entry_chars=max_entry_chars, turns_per_block=turns_per_block)
        if max_memory_entries > 0 and len(entries) > max_memory_entries:
            if max_memory_entries == 1:
                indices = [0]
            else:
                last = len(entries) - 1
                indices = sorted({round(i * last / (max_memory_entries - 1)) for i in range(max_memory_entries)})
            entries = [entries[i] for i in indices]
        if len(entries) < min_memory_entries:
            continue
        example_id = str(record.get("question_id") or record.get("id") or record.get("_id") or record.get("qid") or f"longmem_{index:05d}")
        if "_qa_index" in record:
            example_id = f"{example_id}_qa{record['_qa_index']:03d}"
        examples.append(
            LongMemoryExample(
                example_id=example_id,
                question=question,
                answers=_answers_from_record(record),
                entries=entries,
                answer_session_ids=[str(item) for item in _as_list(record.get("answer_session_ids"))],
                category=str(record.get("category") or record.get("question_type") or record.get("type") or ""),
                source=str(record.get("source") or data_path.name),
                question_date=str(record.get("question_date") or record.get("date") or ""),
            )
        )
    rng = random.Random(seed)
    rng.shuffle(examples)
    if max_samples and max_samples > 0:
        return examples[:max_samples]
    return examples


def _build_store(example: LongMemoryExample) -> MemoryStore:
    store = MemoryStore(example)
    store.append(
        MemoryEntry(
            entry_id="mem_000_system",
            role="system",
            entry_type="system",
            text="Long-running AgentHarness persistent memory.",
            always_resident=True,
            tags=["runtime_envelope"],
        )
    )
    store.append(
        MemoryEntry(
            entry_id="mem_001_current_input",
            role="user",
            entry_type="current_input",
            text=(
                f"Current question date: {example.question_date}\nCurrent user question: {example.question}"
                if example.question_date
                else f"Current user question: {example.question}"
            ),
            always_resident=True,
            tags=["runtime_envelope"],
        )
    )
    for entry in example.entries:
        store.append(entry)
    store.append(
        MemoryEntry(
            entry_id="mem_999_answer_request",
            role="user",
            entry_type="answer_request",
            text=(
                f"Current question date: {example.question_date}\n"
                f"Current user question: {example.question}\n"
                "Use selected long-term memory entries to answer this current question."
                if example.question_date
                else (
                    f"Current user question: {example.question}\n"
                    "Use selected long-term memory entries to answer this current question."
                )
            ),
            always_resident=True,
            tags=["runtime_envelope"],
        )
    )
    return store


def _answer_memory_segment_ids(
    segments: list[TraceSegment],
    answers: list[str],
    answer_session_ids: list[str] | None = None,
) -> list[str]:
    answer_sessions = {str(item) for item in (answer_session_ids or []) if str(item)}
    if answer_sessions:
        hits = [
            segment.segment_id
            for segment in segments
            if getattr(segment, "session_id", None) in answer_sessions
        ]
        if hits:
            return hits
    answer_norms = [_normalize(answer) for answer in answers if _normalize(answer)]
    answer_norms = [answer for answer in answer_norms if answer and answer not in {"unknown", "not enough information"}]
    if not answer_norms:
        return []
    hits = []
    for segment in segments:
        text_norm = _normalize(segment.text)
        if any(answer in text_norm for answer in answer_norms):
            hits.append(segment.segment_id)
    return hits

