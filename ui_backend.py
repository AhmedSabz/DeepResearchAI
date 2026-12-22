"""UI-facing service for the existing DeepResearchAI LangGraph backend."""

import json
import os
import re
import time

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


ROOT = Path(__file__).resolve().parent

HISTORY = ROOT / "research_history"

CITATION = re.compile(r"\[(\d+)\]")


def initial_state(question, max_rounds=3):

    question = question.strip()

    if not question or len(question) > 4000:

        raise ValueError(
            "Enter a question of 1–4,000 characters."
        )

    if (
        type(max_rounds) is not int
        or not 1 <= max_rounds <= 3
    ):

        raise ValueError(
            "Research rounds must be between 1 and 3."
        )

    return {
        "question": question,
        "research_queries": [],
        "previous_queries": [],
        "all_sources": [],
        "sources": [],
        "context": "",
        "claims": [],
        "knowledge_gaps": [],
        "verified_claims": [],
        "unsupported_claims": [],
        "verification_score": 0.0,
        "research_round": 0,
        "max_rounds": max_rounds,
        "termination_reason": "",
        "answer": "",
        "new_passage_count": 0
    }


def run_research(
    graph,
    question,
    max_rounds,
    on_update=lambda node, state: None
):

    state = initial_state(
        question,
        max_rounds
    )

    start = time.perf_counter()

    for update in graph.stream(
        state.copy(),
        config={"recursion_limit": 40},
        stream_mode="updates"
    ):

        for node, values in update.items():

            if isinstance(values, dict):

                state.update(values)

                on_update(
                    node,
                    state.copy()
                )

    if (
        not isinstance(state.get("answer"), str)
        or not state["answer"].strip()
    ):

        raise RuntimeError(
            "The graph completed without a report."
        )

    return {
        "schema_version": 1,
        "id": uuid4().hex,

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "elapsed_seconds": (
            time.perf_counter() - start
        ),

        "result": state,
        "mode": "live"
    }


def citation_stats(state):

    ids = [
        int(x)
        for x in CITATION.findall(
            state.get("answer", "")
        )
    ]

    n = len(
        state.get("sources", [])
    )

    valid = [
        i for i in ids
        if 1 <= i <= n
    ]

    return {
        "total": len(ids),

        "valid": len(valid),

        "invalid": len(ids) - len(valid),

        "validity": (
            len(valid) / len(ids)
            if ids
            else None
        ),

        "cited_ids": sorted(set(valid))
    }


def markdown_report(state):

    lines = [
        state["answer"],
        "\n## Cited sources\n"
    ]

    for i in citation_stats(state)["cited_ids"]:

        source = state["sources"][i - 1]

        lines.append(
            f"[{i}] "
            f"{source.get('title', 'Untitled')}\n"
            f"{source.get('url', '')}\n"
        )

    if not citation_stats(state)["cited_ids"]:

        lines.append(
            "No evidence citations generated."
        )

    return "\n".join(lines)


def save_session(session, folder=HISTORY):

    if session.get("mode") != "live":

        raise ValueError(
            "Only live research sessions can be saved."
        )

    folder = Path(folder)

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    ident = session["id"]

    if not re.fullmatch(
        r"[0-9a-f]{32}",
        ident
    ):

        raise ValueError(
            "Invalid session ID."
        )

    path = folder / (ident + ".json")

    temp = folder / (ident + ".tmp")

    temp.write_text(
        json.dumps(
            session,
            indent=2,
            ensure_ascii=False,
            default=str
        ),
        encoding="utf-8"
    )

    os.replace(temp, path)

    return path


def list_sessions(folder=HISTORY):

    folder = Path(folder)

    sessions = []

    for path in sorted(
        folder.glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True
    ):

        try:

            data = json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )

            if (
                data.get("schema_version") == 1
                and isinstance(
                    data.get("result"),
                    dict
                )
                and isinstance(
                    data["result"].get("answer"),
                    str
                )
            ):

                sessions.append(data)

        except (
            OSError,
            ValueError,
            AttributeError,
            TypeError
        ):

            continue

    return sessions


def delete_session(ident, folder=HISTORY):

    if not re.fullmatch(
        r"[0-9a-f]{32}",
        ident
    ):

        raise ValueError(
            "Invalid session ID."
        )

    path = Path(folder) / (ident + ".json")

    path.unlink(missing_ok=True)


def demo_session():

    # Synthetic fixture.
    # Not an actual model result.

    state = initial_state(
        "How do GPUs accelerate matrix operations?",
        1
    )

    state["sources"] = [
        {
            "title": "Synthetic test passage",
            "url": "",
            "content": (
                "GPUs execute many arithmetic "
                "operations in parallel."
            ),
            "rerank_score": None
        }
    ]

    state["all_sources"] = (
        state["sources"].copy()
    )

    state["verified_claims"] = [
        {
            "claim": (
                "GPUs execute many arithmetic "
                "operations in parallel."
            ),

            "source_ids": [1],

            "evidence": [
                {
                    "source_id": 1,

                    "quotation": (
                        state["sources"][0]["content"]
                    )
                }
            ]
        }
    ]

    state.update(
        research_round=1,

        previous_queries=[
            "Illustrative query"
        ],

        verification_score=1.0,

        termination_reason=(
            "Synthetic demonstration only"
        ),

        answer=(
            "# Example report\n\n"
            "GPUs execute many arithmetic "
            "operations in parallel. [1]\n\n"
            "This is a synthetic UI fixture, "
            "not live research."
        )
    )

    return {
        "schema_version": 1,
        "id": "demo",
        "created_at": "",
        "elapsed_seconds": None,
        "result": state,
        "mode": "demo"
    }