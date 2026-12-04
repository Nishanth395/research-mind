"""Run from the ResearchMind root. Use --init to create the question sheet."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE_URL = "http://127.0.0.1:8000"
DIRECTORY = Path("evaluation")
CASES = DIRECTORY / "researchmind_cases.csv"


def api(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = Request(BASE_URL + path, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=150) as response:
        return json.load(response)


def initialize():
    if CASES.exists():
        raise ValueError(f"{CASES} already exists.")
    documents = api("/documents")["documents"]
    if not documents:
        raise ValueError("Index at least one PDF in the Reader first.")
    DIRECTORY.mkdir(exist_ok=True)
    fields = ["filename", "document_id", "question", "answerable", "expected_pages"]
    row_count = 0
    with CASES.open("x", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(fields)
        for document in documents[:2]:
            for number in range(1, 6):
                writer.writerow([
                    document["filename"], document["document_id"], "",
                    "yes" if number < 5 else "no", "",
                ])
                row_count += 1
    print(f"Created {row_count} rows. Fill in the questions and expected pages in {CASES}.")


def load_cases():
    cases = []
    with CASES.open(newline="", encoding="utf-8-sig") as source:
        for line, case in enumerate(csv.DictReader(source), start=2):
            try:
                question = case["question"].strip()
                document_id = case["document_id"].strip()
                answerable = case["answerable"].strip().lower()
                raw_pages = case["expected_pages"]
                pages = {int(page.strip()) for page in raw_pages.split("|") if page.strip()}
            except KeyError as exc:
                raise ValueError(f"Row {line}: missing column {exc}.") from None
            except (AttributeError, ValueError):
                raise ValueError(f"Row {line}: expected_pages must be integers separated by '|'.") from None
            if not question:
                raise ValueError(f"Row {line}: 'question' is blank.")
            if not document_id:
                raise ValueError(f"Row {line}: 'document_id' is blank.")
            if answerable not in {"yes", "no"}:
                raise ValueError(f"Row {line}: 'answerable' must be 'yes' or 'no' (got {case['answerable']!r}).")
            if answerable == "yes" and not pages:
                raise ValueError(f"Row {line}: answerable='yes' requires at least one page in 'expected_pages'.")
            if answerable == "no" and pages:
                raise ValueError(f"Row {line}: answerable='no' must have blank 'expected_pages'.")
            if any(page < 1 for page in pages):
                raise ValueError(f"Row {line}: page numbers in 'expected_pages' must be >= 1.")
            cases.append((case["filename"], document_id, question, pages))
    if not cases:
        raise ValueError("Add at least one evaluation question.")
    return cases


def timed_request(path, body):
    started = perf_counter()
    try:
        result = api(path, body)
        error = ""
    except HTTPError as exc:
        result = {}
        error = f"HTTP {exc.code}: {exc.read().decode(errors='replace')}"
    except (URLError, TimeoutError, ValueError) as exc:
        result = {}
        error = str(exc)
    return result, round(perf_counter() - started, 3), error


def run(retrieval_only):
    cases = load_cases()
    rows = []
    for number, (filename, document_id, question, expected) in enumerate(cases, start=1):
        for limit in (1, 3) if number % 2 else (3, 1):
            print(f"Question {number}/{len(cases)}, limit={limit}", flush=True)
            body = {"question": question, "document_id": document_id, "limit": limit}
            search, search_seconds, search_error = timed_request("/search", body)
            passages = search.get("results", [])
            retrieved = {hit["page_number"] for hit in passages if hit["filename"] == filename}
            answer, ask_seconds, ask_error = {}, "", ""
            if not retrieval_only and not search_error:
                answer, ask_seconds, ask_error = timed_request("/ask", body)
            rows.append({
                "question_number": number, "filename": filename, "question": question,
                "limit": limit, "answerable": "yes" if expected else "no",
                "expected_pages": "|".join(map(str, sorted(expected))),
                "retrieved_pages": "|".join(map(str, sorted(retrieved))),
                "page_hit": int(bool(expected & retrieved)) if expected and not search_error else "",
                "search_seconds": search_seconds, "ask_seconds": ask_seconds,
                "search_error": search_error, "ask_error": ask_error,
                "answer": answer.get("answer", ""),
                "sources": json.dumps(answer.get("sources", []), ensure_ascii=False),
                "answer_supported_or_correctly_declined": "",
            })

    label = "retrieval" if retrieval_only else "full"
    from datetime import datetime
    report = DIRECTORY / f"researchmind_{label}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    with report.open("x", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    for limit in (1, 3):
        group = [row for row in rows if row["limit"] == limit]
        hits = [row["page_hit"] for row in group if row["page_hit"] != ""]
        times = [row["ask_seconds"] for row in group if row["ask_seconds"] != "" and not row["ask_error"]]
        print(f"Top {limit}: page hits {sum(hits)}/{len(hits)} successful answerable searches.")
        print(f"  Search errors: {sum(bool(row['search_error']) for row in group)}")
        if not retrieval_only:
            print(f"  Answer errors: {sum(bool(row['ask_error']) for row in group)}")
            if times:
                print(f"  Median successful /ask latency: {median(times):.2f}s")
    print(f"Results: {report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--init", action="store_true")
    mode.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()
    try:
        if args.init:
            initialize()
        else:
            run(args.retrieval_only)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Evaluation could not run: {exc}\n")
