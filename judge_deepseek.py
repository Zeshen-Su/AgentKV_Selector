from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
            except Exception:
                continue
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
            if parsed is not None:
                return [str(parsed)]
        return [text]
    return [str(value)]


def _load_reference(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    refs: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        if path.suffix.lower() == ".jsonl":
            for line in handle:
                if line.strip():
                    item = json.loads(line)
                    key = str(item.get("question_id") or item.get("id") or item.get("_id") or item.get("qid") or "")
                    if key:
                        refs[key] = item
        else:
            payload = json.load(handle)
            rows = payload if isinstance(payload, list) else payload.get("data") or payload.get("examples") or payload.get("rows") or []
            for item in rows:
                if isinstance(item, dict):
                    key = str(item.get("question_id") or item.get("id") or item.get("_id") or item.get("qid") or "")
                    if key:
                        refs[key] = item
    return refs


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        return rows
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _first_nonempty(*values: Any) -> str:
    for value in values:
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _answers_from_ref_or_row(ref: dict[str, Any], row: dict[str, Any]) -> list[str]:
    for key in ("answers", "answer", "gold", "gold_answer", "target", "response"):
        if key in ref and ref.get(key) is not None:
            answers = _as_list(ref.get(key))
            if answers:
                return answers
    return _as_list(row.get("answers") or row.get("answer"))


def _question_from_ref_or_row(ref: dict[str, Any], row: dict[str, Any]) -> str:
    return _first_nonempty(
        ref.get("question"),
        ref.get("query"),
        ref.get("input"),
        ref.get("prompt"),
        row.get("question"),
        row.get("query"),
    )


def _category_from_ref_or_row(ref: dict[str, Any], row: dict[str, Any]) -> str:
    return _first_nonempty(
        ref.get("question_type"),
        ref.get("category"),
        ref.get("type"),
        row.get("category"),
        row.get("question_type"),
        "multi-session",
    )


def build_anscheck_prompt(task: str, question: str, answer: str, response: str, abstention: bool = False) -> str:
    if abstention:
        return (
            "I will give you an unanswerable question, an explanation, and a response from a model. "
            "Please answer yes if the model correctly identifies the question as unanswerable. "
            "The model could say that the information is incomplete, or some other information is given "
            "but the asked information is not.\n\n"
            f"Question: {question}\n\nExplanation: {answer}\n\nModel Response: {response}\n\n"
            "Does the model correctly identify the question as unanswerable? Answer yes or no only."
        )
    if task == "temporal-reasoning":
        extra = (
            " In addition, do not penalize off-by-one errors for the number of days. If the question asks "
            "for the number of days/weeks/months, etc., and the model makes off-by-one errors, the model's "
            "response is still correct."
        )
        label = "Correct Answer"
    elif task == "knowledge-update":
        extra = (
            " If the response contains some previous information along with an updated answer, the response "
            "should be considered correct as long as the updated answer is the required answer."
        )
        label = "Correct Answer"
    elif task == "single-session-preference":
        extra = (
            " The model does not need to reflect all the points in the rubric. The response is correct as "
            "long as it recalls and utilizes the user's personal information correctly."
        )
        label = "Rubric"
    else:
        extra = ""
        label = "Correct Answer"
    return (
        "I will give you a question, a correct answer or rubric, and a response from a model. "
        "Please answer yes if the response satisfies the answer/rubric. Otherwise, answer no. "
        "If the response is equivalent to the correct answer or contains all intermediate steps needed "
        "to get the correct answer, answer yes. If it only contains a subset of required information, "
        f"answer no.{extra}\n\n"
        f"Question: {question}\n\n{label}: {answer}\n\nModel Response: {response}\n\n"
        "Is the model response correct? Answer yes or no only."
    )


def call_deepseek(api_key: str, model: str, base_url: str, prompt: str, timeout: int) -> tuple[str, dict[str, Any]]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 10,
        "stream": False,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    for attempt in range(5):
        request = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
            text = (raw["choices"][0]["message"].get("content") or "").strip()
            return text, raw
        except (HTTPError, URLError, TimeoutError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("DeepSeek retry loop ended unexpectedly")


def _is_yes(text: str) -> bool:
    return text.strip().lower().startswith("yes")


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepSeek semantic judge for AgentKV LongMemEval rows.")
    parser.add_argument("--rows-file", required=True, help="CSV/JSONL rows from run_selector_sweep.py.")
    parser.add_argument("--ref-file", default="", help="Optional LongMemEval reference JSON/JSONL with question/category fields.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Write prompts without calling DeepSeek.")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    rows = _load_rows(Path(args.rows_file))
    if args.limit > 0:
        rows = rows[: args.limit]
    refs = _load_reference(Path(args.ref_file)) if args.ref_file else {}

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not args.dry_run and not api_key:
        raise RuntimeError(f"Set {args.api_key_env} before calling DeepSeek, or pass --dry-run.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    detail_path = out_dir / "deepseek_judge_details.jsonl"
    prompt_path = out_dir / "deepseek_judge_prompts.jsonl"

    detail_rows = []
    with detail_path.open("w", encoding="utf-8") as detail_out, prompt_path.open("w", encoding="utf-8") as prompt_out:
        for index, row in enumerate(rows, 1):
            row_id = str(row.get("id") or row.get("question_id") or "")
            ref = refs.get(row_id, {})
            question = _question_from_ref_or_row(ref, row)
            answers = _answers_from_ref_or_row(ref, row)
            response = _first_nonempty(row.get("prediction"), row.get("raw_prediction"), row.get("response"))
            task = _category_from_ref_or_row(ref, row)
            abstention = "_abs" in row_id or any("unknown" in answer.lower() for answer in answers)
            prompt = build_anscheck_prompt(task, question, " / ".join(answers), response, abstention=abstention)

            prompt_out.write(json.dumps({"id": row_id, "prompt": prompt}, ensure_ascii=False) + "\n")
            if args.dry_run:
                judge_response = "DRY_RUN"
                raw = {}
            else:
                judge_response, raw = call_deepseek(api_key, args.model, args.base_url, prompt, args.timeout)

            detail = {
                "id": row_id,
                "method": row.get("method") or row.get("policy"),
                "target_saving": row.get("target_saving") or row.get("target_kv_saving"),
                "actual_saving": row.get("actual_saving") or row.get("estimated_kv_reduction"),
                "prompt_tokens": row.get("prompt_tokens"),
                "token_f1": row.get("token_f1"),
                "prediction": response,
                "answers": answers,
                "judge_response": judge_response,
                "judge_correct": None if args.dry_run else _is_yes(judge_response),
                "usage": raw.get("usage", {}),
            }
            detail_rows.append(detail)
            detail_out.write(json.dumps(detail, ensure_ascii=False) + "\n")
            print(f"[{index}/{len(rows)}] {row_id} {detail['method']} -> {judge_response}", flush=True)

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in detail_rows:
        groups.setdefault((str(row["method"]), str(row["target_saving"])), []).append(row)

    summary_rows = []
    for (method, target), group in sorted(groups.items()):
        judged = [row for row in group if row["judge_correct"] is not None]
        correct = sum(1 for row in judged if row["judge_correct"])
        summary_rows.append(
            {
                "method": method,
                "target_saving": target,
                "count": len(group),
                "judge_accuracy": "" if not judged else correct / len(judged),
                "mean_token_f1": sum(float(row["token_f1"] or 0) for row in group) / max(1, len(group)),
                "mean_actual_saving": sum(float(row["actual_saving"] or 0) for row in group) / max(1, len(group)),
            }
        )

    summary_path = out_dir / "deepseek_judge_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]) if summary_rows else ["method", "target_saving", "count"])
        writer.writeheader()
        writer.writerows(summary_rows)
    print(summary_path)


if __name__ == "__main__":
    main()

