import json
import os

from pathlib import Path
from urllib.parse import urlsplit

import streamlit as st
import plotly.graph_objects as go

from ui_backend import (
    ROOT,
    run_research,
    citation_stats,
    markdown_report,
    save_session,
    list_sessions,
    delete_session,
    demo_session
)


st.set_page_config(
    page_title="DeepResearch AI",
    page_icon="🔎",
    layout="wide"
)


LABELS = {
    "planning": "Research planning",
    "research": "Web research",
    "context": "Hybrid evidence retrieval",
    "analysis": "Evidence analysis",
    "verification": "Claim verification",
    "reflection": "Research reflection",
    "generation": "Report generation"
}


@st.cache_resource
def load_graph():

    from workflows.graph import build_graph

    return build_graph()


def show_url(url):

    if isinstance(url, str):

        try:

            parsed = urlsplit(url)

            if (
                parsed.scheme in ("http", "https")
                and parsed.hostname
            ):

                st.link_button(
                    "Open source",
                    url
                )

        except ValueError:

            pass

        st.text(url)


def render_report(session):

    state = session["result"]

    demo = session.get("mode") == "demo"

    if demo:

        st.warning(
            "Synthetic demo — not a live research "
            "result or measured performance."
        )

    st.subheader(state["question"])

    columns = st.columns(4)

    columns[0].metric(
        "Sources collected",
        len(state["all_sources"])
    )

    columns[1].metric(
        "Retained claims",
        len(state["verified_claims"])
    )

    columns[2].metric(
        "Research rounds",
        state["research_round"]
    )

    elapsed = session.get(
        "elapsed_seconds"
    )

    columns[3].metric(
        "Research time",
        "N/A" if elapsed is None
        else f"{elapsed / 60:.2f} min"
    )

    stats = citation_stats(state)

    columns = st.columns(4)

    columns[0].metric(
        "Evidence passages",
        len(state["sources"])
    )

    columns[1].metric(
        "Logical queries",
        len(state["previous_queries"])
    )

    columns[2].metric(
        "Final round acceptance",
        f"{state['verification_score']:.1%}"
    )

    columns[3].metric(
        "Citation ID validity",
        "N/A" if stats["validity"] is None
        else f"{stats['validity']:.1%}"
    )

    st.caption(
        "Acceptance is an internal model judgment, "
        "not factual accuracy. Citation ID validity "
        "checks identifier ranges only."
    )

    st.info(
        "Termination: "
        + state["termination_reason"]
    )

    if not state["verified_claims"]:

        st.warning(
            "No claims were accepted. "
            "This report does not establish "
            "an answer to the question."
        )

    report_tab, evidence_tab, analysis_tab = st.tabs([
        "Research Report",
        "Evidence Explorer",
        "Research Analysis"
    ])

    # Report viewer

    with report_tab:

        st.markdown(
            state["answer"],
            unsafe_allow_html=False
        )

        st.subheader("Cited Sources")

        for source_id in stats["cited_ids"]:

            source = state["sources"][
                source_id - 1
            ]

            st.text(
                f"[{source_id}] "
                f"{source.get('title', 'Untitled')}"
            )

            show_url(
                source.get("url", "")
            )

        if not stats["cited_ids"]:

            st.caption(
                "No evidence citations generated."
            )

        col1, col2 = st.columns(2)

        col1.download_button(
            "Download Markdown",
            data=markdown_report(state),
            file_name="research_report.md",
            mime="text/markdown",
            key="md"
        )

        col2.download_button(
            "Download JSON",

            data=json.dumps(
                session,
                indent=2,
                ensure_ascii=False,
                default=str
            ),

            file_name="research_report.json",
            mime="application/json",
            key="json"
        )

    # Evidence explorer

    with evidence_tab:

        st.subheader("Retrieved Evidence")

        for index, source in enumerate(
            state["sources"],
            start=1
        ):

            with st.expander(
                f"[{index}] "
                f"{source.get('title', 'Untitled')}"
            ):

                show_url(
                    source.get("url", "")
                )

                score_fields = [
                    (
                        "rerank_score",
                        "Reranker logit"
                    ),
                    (
                        "source_quality_score",
                        "Source quality heuristic"
                    ),
                    (
                        "final_score",
                        "Combined ranking score"
                    )
                ]

                for key, label in score_fields:

                    if isinstance(
                        source.get(key),
                        (int, float)
                    ):

                        st.caption(
                            f"{label}: "
                            f"{source[key]:.4f}"
                        )

                st.text(
                    source.get("content", "")
                )

        st.subheader(
            "Claim-to-Evidence Mapping"
        )

        for index, item in enumerate(
            state["verified_claims"],
            start=1
        ):

            with st.expander(
                f"Claim {index}: "
                f"{item['claim']}"
            ):

                st.write(
                    "Source IDs:",
                    item.get("source_ids", [])
                )

                for evidence in item.get(
                    "evidence",
                    []
                ):

                    st.caption(
                        f"Source "
                        f"[{evidence['source_id']}] "
                        f"— Extracted quotation"
                    )

                    st.text(
                        evidence["quotation"]
                    )

    # Research analysis

    with analysis_tab:

        sections = [
            (
                "Research Queries",
                "previous_queries"
            ),
            (
                "Remaining Knowledge Gaps",
                "knowledge_gaps"
            ),
            (
                "Final-Round Rejected Claims",
                "unsupported_claims"
            )
        ]

        for heading, key in sections:

            st.subheader(heading)

            for item in state.get(key, []):

                st.text(
                    "• " + str(item)
                )

            if not state.get(key):

                st.caption(
                    "None recorded."
                )


def chart(
    title,
    labels,
    values,
    ylabel,
    fmt=None
):

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color="#818CF8"
        )
    )

    fig.update_layout(
        title=title,
        yaxis_title=ylabel,
        template="plotly_dark",
        height=340,

        margin=dict(
            l=20,
            r=20,
            t=65,
            b=25
        )
    )

    if fmt:

        fig.update_yaxes(
            tickformat=fmt
        )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def benchmarks():

    st.header(
        "ML Engineering Benchmarks"
    )

    st.caption(
        "Historical project measurements, "
        "not measurements of the current "
        "machine or live research latency."
    )

    columns = st.columns(4)

    metrics = [
        (
            "SciFact Recall@10",
            "83.28%"
        ),
        (
            "MRR@10 Improvement",
            "7.33%"
        ),
        (
            "FP16 GPU Speedup",
            "4.09×"
        ),
        (
            "Peak GPU Memory Reduction",
            "47.27%"
        )
    ]

    for column, (label, value) in zip(
        columns,
        metrics
    ):

        column.metric(
            label,
            value
        )

    # Retrieval benchmarks

    st.subheader(
        "Retrieval — SciFact Held-Out Test"
    )

    st.caption(
        "300 queries across 5,183 documents. "
        "This benchmark predates the "
        "source-quality heuristic."
    )

    names = [
        "BM25",
        "FAISS",
        "Hybrid RRF",
        "Pretrained reranker",
        "Fine-tuned reranker"
    ]

    retrieval_metrics = [
        (
            "Recall@10",
            [
                0.7740,
                0.7833,
                0.8242,
                0.8189,
                0.8328
            ]
        ),

        (
            "MRR@10",
            [
                0.6186,
                0.6047,
                0.6497,
                0.6523,
                0.7001
            ]
        ),

        (
            "NDCG@10",
            [
                0.6519,
                0.6451,
                0.6878,
                0.6866,
                0.7273
            ]
        )
    ]

    fig = go.Figure()

    for label, values in retrieval_metrics:

        fig.add_bar(
            name=label,
            x=names,
            y=values
        )

    fig.update_layout(
        barmode="group",
        template="plotly_dark",
        height=420,

        yaxis=dict(
            range=[0, 1],
            tickformat=".0%"
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Model training

    st.subheader(
        "Model Training — 4,175 Training Pairs"
    )

    fig = go.Figure()

    fig.add_scatter(
        x=[1, 2, 3],

        y=[
            0.4978368659647639,
            0.34655358638949024,
            0.30012099228933187
        ],

        name="Training loss",
        mode="lines+markers"
    )

    fig.add_scatter(
        x=[1, 2, 3],

        y=[
            0.3570130890324002,
            0.32781842521258764,
            0.32508132784139543
        ],

        name="Validation loss",
        mode="lines+markers"
    )

    fig.update_layout(
        template="plotly_dark",
        xaxis_title="Epoch",
        yaxis_title="BCE Loss",
        height=340
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # GPU benchmarks

    st.subheader(
        "Inference — NVIDIA T4, Batch Size 32"
    )

    st.caption(
        "Forward pass only: pretokenized, "
        "device-resident inputs. Excludes web "
        "search, tokenization and LLM generation."
    )

    col1, col2 = st.columns(2)

    with col1:

        chart(
            "Inference Throughput",

            [
                "CPU FP32",
                "GPU FP32",
                "GPU FP16"
            ],

            [
                13.429,
                507.2834,
                2076.9154
            ],

            "Pairs / Second"
        )

    with col2:

        chart(
            "Peak Allocated GPU Memory",

            [
                "GPU FP32",
                "GPU FP16"
            ],

            [
                226.9668,
                119.6782
            ],

            "MiB"
        )

    chart(
        "Batch Inference Latency",

        [
            "CPU FP32",
            "GPU FP32",
            "GPU FP16"
        ],

        [
            2382.894,
            63.0811,
            15.4075
        ],

        "Milliseconds"
    )

    # Research quality benchmarks

    st.subheader(
        "End-to-End Research Quality"
    )

    st.caption(
        "Five questions per run. Baseline: "
        "four complete evaluations. Optimized: "
        "three complete evaluations. Metric "
        "sample counts differ. Semantic scores "
        "are local model judgments."
    )

    metric_names = [
        "Faithfulness",
        "Relevance",
        "Completeness",
        "Citation correctness",
        "Citation validity",
        "Source diversity"
    ]

    baseline_scores = [
        0.8125,
        0.7,
        0.7,
        0.6,
        1.0,
        0.88
    ]

    optimized_scores = [
        0.5625,
        0.5625,
        0.5625,
        0.4166667,
        0.75,
        0.8571429
    ]

    fig = go.Figure()

    fig.add_bar(
        name="Baseline",
        x=metric_names,
        y=baseline_scores
    )

    fig.add_bar(
        name="Optimized",
        x=metric_names,
        y=optimized_scores
    )

    fig.update_layout(
        barmode="group",
        template="plotly_dark",
        height=420,

        yaxis=dict(
            range=[0, 1],
            tickformat=".0%"
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.warning(
        "Research quality regressed in the "
        "optimized run. One question failed "
        "with an Ollama generation error; "
        "another produced no accepted claims. "
        "These results do not establish "
        "production-grade reliability."
    )

    for group in [
        "baseline",
        "optimized"
    ]:

        path = (
            ROOT
            / "evaluation"
            / "results"
            / group
            / "research_summary.json"
        )

        if path.is_file():

            st.download_button(
                f"Download {group} summary",

                data=path.read_bytes(),

                file_name=(
                    f"{group}_research_summary.json"
                ),

                mime="application/json"
            )


def health():

    st.header("Backend Health")

    st.caption(
        "Local checks only. No Tavily "
        "search credits are consumed."
    )

    if st.button("Run Diagnostics"):

        # Environment configuration

        try:

            from dotenv import load_dotenv

            load_dotenv(
                ROOT / ".env"
            )

            st.write(
                "Tavily API key configured:",
                bool(
                    os.getenv("TAVILY_API_KEY")
                )
            )

        except Exception:

            st.error(
                "Unable to load "
                "environment configuration."
            )

        # PyTorch and LangGraph

        try:

            import torch

            from core.config import (
                DEVICE,
                PRECISION,
                MODEL_PATH
            )

            st.write(
                "PyTorch:",
                torch.__version__
            )

            st.write(
                "CUDA available:",
                torch.cuda.is_available()
            )

            st.write(
                "Configured device:",
                str(DEVICE)
            )

            st.write(
                "Precision:",
                str(PRECISION)
            )

            st.write(
                "Reranker:",
                Path(str(MODEL_PATH)).name
            )

            checkpoint = (
                ROOT
                / "models"
                / "finetuned-reranker"
                / "config.json"
            )

            st.write(
                "Local fine-tuned checkpoint present:",
                checkpoint.is_file()
            )

            load_graph()

            st.success(
                "LangGraph compiled successfully."
            )

        except Exception as error:

            st.error(
                "Backend configuration or graph "
                f"check failed "
                f"({type(error).__name__}). "
                "See local terminal."
            )

        # Ollama

        try:

            import requests

            response = requests.get(
                "http://127.0.0.1:11434/api/tags",
                timeout=3
            )

            response.raise_for_status()

            models = [
                model.get("name", "")
                for model in response.json().get(
                    "models",
                    []
                )
            ]

            st.write(
                "Ollama models:",
                models
            )

            if "qwen2.5:3b" not in models:

                st.warning(
                    "Expected Qwen model was not "
                    "found in the local model list."
                )

            else:

                st.success(
                    "Local Ollama and expected "
                    "model available."
                )

        except Exception:

            st.warning(
                "Local Ollama endpoint unavailable. "
                "Start Ollama and check the model."
            )

    st.caption(
        "Diagnostics do not validate Tavily "
        "authentication, model inference, "
        "GPU execution, or answer quality."
    )


# Sidebar navigation

with st.sidebar:

    st.title("DeepResearch AI")

    st.caption(
        "Autonomous Agentic Research"
    )

    page = st.radio(
        "Navigation",
        [
            "Research",
            "History",
            "Benchmarks",
            "Backend Health"
        ]
    )

    st.divider()

    st.caption(
        "Local Python · LangGraph · "
        "PyTorch · Ollama"
    )


# Research workspace

if page == "Research":

    st.title("Research Workspace")

    st.caption(
        "Plan, retrieve, verify and report "
        "with traceable evidence."
    )

    with st.form("research_form"):

        question = st.text_area(
            "Research Question",
            max_chars=4000,
            height=120,
            placeholder=(
                "Compare dense and sparse "
                "retrieval for RAG."
            )
        )

        rounds = st.slider(
            "Maximum Research Rounds",
            min_value=1,
            max_value=3,
            value=1
        )

        persist = st.checkbox(
            "Save Completed Report Locally",
            value=False
        )

        start = st.form_submit_button(
            "Start Live Research",
            type="primary"
        )

    if st.button("Load Offline UI Demo"):

        st.session_state[
            "report"
        ] = demo_session()

    if start:

        if not question.strip():

            st.warning(
                "Enter a research question."
            )

        else:

            st.session_state.pop(
                "report",
                None
            )

            with st.status(
                "Running Research...",
                expanded=True
            ) as status:

                def update(node, state):

                    st.write(
                        f"Completed: "
                        f"{LABELS.get(node, node)} "
                        f"· Round "
                        f"{state['research_round']}"
                    )

                    if node in (
                        "planning",
                        "reflection"
                    ):

                        for query in state[
                            "research_queries"
                        ]:

                            st.text(query)

                    if node == "research":

                        st.write(
                            "Sources collected:",
                            len(
                                state["all_sources"]
                            )
                        )

                    if node == "verification":

                        st.write(
                            "Retained claims:",
                            len(
                                state["verified_claims"]
                            )
                        )

                try:

                    session = run_research(
                        load_graph(),
                        question,
                        rounds,
                        update
                    )

                    st.session_state[
                        "report"
                    ] = session

                    status.update(
                        label="Research Completed",
                        state="complete",
                        expanded=False
                    )

                    if persist:

                        try:

                            save_session(session)

                        except OSError:

                            st.warning(
                                "Report completed but "
                                "could not be saved. "
                                "Download it instead."
                            )

                except Exception as error:

                    # No automatic full-run retry.
                    # Repeating research may consume
                    # additional search credits.

                    status.update(
                        label="Research Failed",
                        state="error"
                    )

                    st.error(
                        f"Research stopped "
                        f"({type(error).__name__}). "
                        "Check the local terminal and "
                        "Backend Health before retrying. "
                        "No completed report was saved."
                    )

                    print(
                        "[UI] Research failed: "
                        f"{type(error).__name__}"
                    )

    if "report" in st.session_state:

        render_report(
            st.session_state["report"]
        )


# Research history

elif page == "History":

    st.title("Saved Research")

    st.caption(
        "Reports are stored locally in "
        "research_history/. Save only questions "
        "and evidence you are comfortable retaining."
    )

    sessions = list_sessions()

    if not sessions:

        st.info(
            "No saved reports yet."
        )

    else:

        selected = st.selectbox(
            "Select a Report",

            range(len(sessions)),

            format_func=lambda index: (
                sessions[index]["created_at"][:19]
                + " · "
                + sessions[index]["result"]["question"][:90]
            )
        )

        session = sessions[selected]

        if st.button(
            "Delete Selected Saved Report"
        ):

            delete_session(
                session["id"]
            )

            if (
                st.session_state.get(
                    "report",
                    {}
                ).get("id")
                == session["id"]
            ):

                st.session_state.pop(
                    "report",
                    None
                )

            st.rerun()

        render_report(session)


# Benchmarks

elif page == "Benchmarks":

    benchmarks()


# Backend health

else:

    health()


st.divider()

st.caption(
    "DeepResearch AI · Local Research Prototype "
    "· Automated evidence checks are not "
    "a guarantee of factual correctness."
)