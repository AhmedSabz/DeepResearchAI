# DeepResearch AI

### Autonomous Multi-Agent Research System with GPU-Optimized Hybrid RAG

DeepResearch AI is an autonomous research platform that transforms complex questions into structured, evidence-grounded reports through multi-agent orchestration, hybrid information retrieval, fine-tuned transformer models, iterative claim verification, and deterministic citation generation.

The system integrates LangGraph, PyTorch, CUDA, FAISS, BM25, Hugging Face, Ollama, and Streamlit to provide an interactive end-to-end research experience.

## Highlights

| Metric | Result |
|---|---:|
| SciFact Recall@10 | **83.28%** |
| MRR@10 Improvement | **7.33%** |
| NDCG@10 Improvement | **5.93%** |
| GPU FP16 Inference Speedup | **4.09x** |
| Peak GPU Memory Reduction | **47.27%** |
| GPU Inference Throughput | **2,077 pairs/sec** |
| Training Pairs | **4,175** |
| Evaluation Corpus | **5,183 Documents** |
| Held-Out Retrieval Queries | **300** |

Retrieval improvements are measured against the pretrained cross-encoder baseline. GPU performance measurements compare FP16 and FP32 inference on an NVIDIA T4 at batch size 32.

---

## Features

### Autonomous Multi-Agent Research

- LLM-powered research planning and question decomposition.
- Autonomous web research using Tavily.
- LangGraph-based workflow orchestration.
- Iterative research and reflection.
- Knowledge gap identification.
- Quotation-backed claim verification.
- Persistent evidence and claim retention.
- Deterministic citation assignment.
- Conditional routing and research stagnation detection.
- Bounded research iterations.

### Hybrid Retrieval-Augmented Generation

- Transformer-based semantic embeddings.
- FAISS vector similarity search.
- BM25 sparse retrieval.
- Reciprocal Rank Fusion (RRF).
- Fine-tuned MiniLM cross-encoder reranking.
- Source credibility heuristics.
- Domain diversification.
- Evidence passage deduplication.
- Stable citation identifiers.

### Machine Learning and GPU Optimization

- Supervised cross-encoder fine-tuning using PyTorch.
- Hard-negative mining using BM25 and FAISS.
- CUDA-accelerated model training.
- FP16 mixed-precision training.
- Batched transformer inference.
- Automatic CPU/GPU device selection.
- GPU throughput, latency, and memory benchmarking.
- Model checkpoint selection using validation loss.

### Interactive Research Dashboard

- Streamlit-based research workspace.
- Live LangGraph execution tracking.
- Configurable research iterations.
- Structured research report viewer.
- Evidence and quotation explorer.
- Claim-to-source mapping.
- Citation identifier validation.
- Research session history.
- Markdown and JSON report exports.
- Interactive ML benchmark visualizations.
- Backend health diagnostics.
- Offline demonstration mode.

### Reliability

- Bounded web search retries.
- Configurable search request timeouts.
- Graceful search failure handling.
- JSON response validation.
- Query and URL deduplication.
- Fabricated quotation rejection.
- Invalid citation filtering.
- Explicit reporting of unresolved research gaps.

---

## System Architecture

```mermaid
flowchart TD
    UI[Streamlit Dashboard] --> Service[Research Service Layer]
    Service --> Q[Research Question]
    Q --> P[Planning Agent]
    P --> R[Research Agent]
    R --> W[Tavily Web Search]
    W --> D[Document Chunking]

    D --> B[BM25 Sparse Retrieval]
    D --> F[FAISS Dense Retrieval]

    B --> H[Reciprocal Rank Fusion]
    F --> H

    H --> C[Fine-Tuned MiniLM Cross-Encoder]
    C --> SQ[Source Quality and Diversification]
    SQ --> E[Persistent Evidence Store]

    E --> A[Analysis Agent]
    A --> V[Verification Agent]
    V --> CV[Quotation and Citation Validation]
    CV --> DEC{Sufficient Evidence or Stop Condition?}

    DEC -->|Additional Research| REF[Reflection Agent]
    REF --> R

    DEC -->|Generate Report| G[Deterministic Report Generation]
    G --> OUT[Research Report and Citations]

    OUT --> UI
    OUT --> HIST[Local Research History]
    OUT --> EXP[Markdown and JSON Export]
```

---

## Research Workflow

### 1. Research Planning

The planning agent decomposes complex research questions into focused web search queries while encouraging authoritative and primary sources.

### 2. Autonomous Web Research

The research agent executes search queries using Tavily, normalizes source URLs, filters duplicate sources, and accumulates evidence across research rounds.

### 3. Hybrid Evidence Retrieval

Retrieved documents are divided into overlapping passages and indexed using dense and sparse retrieval techniques.

The system combines:

- FAISS semantic similarity search.
- BM25 lexical matching.
- Reciprocal Rank Fusion.
- Cross-encoder relevance scoring.
- Source quality heuristics.
- Domain diversification.

### 4. Evidence Analysis

The analysis agent extracts factual claims and identifies unresolved components of the original research question.

### 5. Claim Verification

The verification agent evaluates claims against retrieved evidence and returns supporting source identifiers and quotations.

Deterministic validation confirms that:

- Referenced source identifiers exist.
- Supporting quotations appear in their specified evidence passages.
- Invalid or fabricated quotations are rejected.

Semantic support is assessed by the LLM and is not guaranteed by quotation matching alone.

### 6. Iterative Reflection

The reflection agent generates additional search queries when evidence is insufficient.

Research terminates when:

- Evidence requirements are satisfied.
- The maximum research rounds are reached.
- No new research queries are generated.
- Research stagnation is detected.

### 7. Report Generation

Accepted findings are assembled into a structured research report using deterministic citation assignment.

Reports include:

- Research question.
- Evidence-linked findings.
- Supporting citations.
- Remaining knowledge gaps.
- Research limitations.
- Research statistics.
- Termination reason.

---

## Hybrid RAG Pipeline

```mermaid
flowchart TD
    Q[Research Query] --> BM[BM25 Retriever]
    Q --> EM[Transformer Query Embedding]
    EM --> FA[FAISS Vector Search]

    BM --> RRF[Reciprocal Rank Fusion]
    FA --> RRF

    RRF --> CE[Fine-Tuned Cross-Encoder]
    CE --> SQ[Source Quality Scoring]
    SQ --> DV[Domain Diversification]
    DV --> TOP[Top Evidence Passages]
```

### Embedding Model

- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Embedding dimension: 384
- Normalized sentence embeddings
- FAISS inner-product similarity search
- Batched embedding generation

### Cross-Encoder

- Base model: `cross-encoder/ms-marco-MiniLM-L6-v2`
- Framework: PyTorch and Hugging Face Transformers
- Fine-tuned on SciFact query-document relevance pairs
- Supports CPU FP32 and CUDA FP32/FP16 inference

### Reciprocal Rank Fusion

Dense and sparse retrieval rankings are combined using:

$$
RRF(d) = \sum_{r \in R} \frac{1}{k + rank_r(d)}
$$

The retrieval implementation uses a fusion constant of 60.

### Credibility-Aware Ranking

Normalized cross-encoder relevance is combined with a domain-based source quality heuristic:

$$
S_{final} = 0.85S_{relevance} + 0.15S_{quality}
$$

Source quality scores are heuristic preferences rather than calibrated measures of factual correctness.

---

## Model Training

The MiniLM cross-encoder was fine-tuned using the SciFact dataset from the BEIR benchmark.

### Dataset

| Dataset Property | Value |
|---|---:|
| Corpus Documents | 5,183 |
| Total Queries | 1,109 |
| Original Training Queries | 809 |
| Training Split Queries | 728 |
| Validation Split Queries | 81 |
| Held-Out Test Queries | 300 |
| Training Pairs | 4,175 |
| Validation Pairs | 420 |

### Training Pair Generation

Training examples were generated using:

- Positive query-document relevance judgments.
- BM25 hard-negative mining.
- FAISS hard-negative mining.
- Random negative sampling.
- Query-level training and validation separation.

| Training Pair Type | Count |
|---|---:|
| Positive Pairs | 835 |
| Hard Negatives | 2,505 |
| Random Negatives | 835 |
| Total | 4,175 |

### Training Configuration

| Parameter | Configuration |
|---|---|
| Model | MiniLM Cross-Encoder |
| Framework | PyTorch |
| Accelerator | NVIDIA T4 |
| Precision | FP16 Mixed Precision |
| Optimizer | AdamW |
| Learning Rate | 2e-5 |
| Weight Decay | 0.01 |
| Batch Size | 16 |
| Maximum Sequence Length | 256 |
| Epochs | 3 |
| Loss Function | BCEWithLogitsLoss |
| Learning Rate Scheduler | Linear with Warmup |
| Warmup Ratio | 10% |
| Gradient Clipping | 1.0 |
| Random Seed | 42 |

Training uses automatic mixed precision, gradient scaling, and validation-based checkpoint selection.

### Training Results

| Epoch | Training Loss | Validation Loss |
|---:|---:|---:|
| 1 | 0.4978 | 0.3570 |
| 2 | 0.3466 | 0.3278 |
| 3 | 0.3001 | 0.3251 |

- Training loss reduction: **39.71%**
- Validation loss reduction: **8.94%**

---

## Retrieval Benchmark

Retrieval performance was evaluated using 300 held-out SciFact queries across 5,183 documents.

| Retrieval Method | Recall@5 | Recall@10 | MRR@10 | NDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.7284 | 0.7740 | 0.6186 | 0.6519 |
| FAISS | 0.7379 | 0.7833 | 0.6047 | 0.6451 |
| Hybrid RRF | 0.7445 | 0.8242 | 0.6497 | 0.6878 |
| Hybrid + Pretrained Reranker | 0.7518 | 0.8189 | 0.6523 | 0.6866 |
| **Hybrid + Fine-Tuned Reranker** | **0.7788** | **0.8328** | **0.7001** | **0.7273** |

### Fine-Tuning Improvements

Compared with the pretrained reranker:

- **7.33% improvement in MRR@10**
- **5.93% improvement in NDCG@10**
- **83.28% Recall@10**

The SciFact retrieval benchmark was conducted before the introduction of source credibility heuristics and domain diversification.

---

## CUDA Inference Optimization

Transformer inference was benchmarked across CPU FP32, GPU FP32, and GPU FP16 execution.

### Optimization Techniques

- CUDA acceleration.
- FP16 inference.
- Batched query-document processing.
- PyTorch inference mode.
- Device-resident benchmark inputs.
- CUDA synchronization for accurate timing.
- GPU memory profiling.
- Cached embedding and reranking models.

### Inference Benchmark

NVIDIA T4, batch size 32, sequence length 256.

| Execution Mode | Batch Latency | Throughput | Peak Allocated GPU Memory |
|---|---:|---:|---:|
| CPU FP32 | 2,382.89 ms | 13.43 pairs/sec | N/A |
| GPU FP32 | 63.08 ms | 507.28 pairs/sec | 226.97 MiB |
| **GPU FP16** | **15.41 ms** | **2,076.92 pairs/sec** | **119.68 MiB** |

### Performance Improvements

GPU FP16 compared with GPU FP32:

- **4.09x inference speedup**
- **47.27% reduction in peak allocated GPU memory**
- **2,077 query-document pairs per second**

GPU FP16 achieved approximately 154.66x higher throughput than the measured CPU FP32 configuration at batch size 32.

These measurements represent model forward-pass performance and exclude tokenization, host-device transfers, retrieval, web search, and LLM report generation.

They do not represent end-to-end application latency.

### Precision Validation

FP16 and FP32 inference produced identical retrieval metrics on the validation evaluation:

| Metric | FP32 | FP16 |
|---|---:|---:|
| Recall@5 | 0.9877 | 0.9877 |
| MRR@5 | 0.8584 | 0.8584 |
| NDCG@5 | 0.8868 | 0.8868 |

---

## Research Quality Evaluation

The research evaluation framework measures:

- Faithfulness.
- Answer relevance.
- Answer completeness.
- Semantic citation correctness.
- Citation identifier validity.
- Source diversity.
- Research latency.
- Evaluation latency.
- Research iterations.

### Baseline vs. Optimized Workflow

| Metric | Baseline | Optimized |
|---|---:|---:|
| Faithfulness | 81.25% | 56.25% |
| Answer Relevance | 70.00% | 56.25% |
| Answer Completeness | 70.00% | 56.25% |
| Citation Correctness | 60.00% | 41.67% |
| Citation Validity | 100.00% | 75.00% |
| Source Diversity | 88.00% | 85.71% |
| Mean Research Latency | 735.90 s | 639.61 s |
| Mean Evaluation Latency | 211.64 s | 363.30 s |
| Mean Research Rounds | 3.00 | 2.50 |
| Mean Search Queries | 7.00 | 5.75 |

Both runs used five research questions. The baseline produced four complete evaluations, while the optimized run produced three complete evaluations, one partial evaluation, and one failed execution.

Metric sample counts differ between runs.

The optimized workflow introduced stricter quotation validation, deterministic citations, persistent evidence retention, and search reliability safeguards. However, measured semantic research quality declined.

One optimized research question failed due to an Ollama generation error, and another produced no accepted findings.

Across the three optimized reports containing citations, all 22 generated citation identifiers were valid. The fourth evaluated report contained no citations and received a citation validity score of zero under the benchmark's scoring convention.

Semantic evaluation scores are LLM-based judgments and should not be interpreted as independently established factual accuracy.

---

## Interactive Web Application

DeepResearch AI provides a Streamlit dashboard connected directly to the existing LangGraph research engine.

### Research Workspace

- Enter custom research questions.
- Configure maximum research rounds.
- Track completed research agents.
- View research statistics.
- Inspect evidence-grounded reports.
- Download Markdown and JSON results.

### Evidence Explorer

- Inspect retrieved passages.
- View source URLs.
- Inspect cross-encoder relevance scores.
- Examine source quality scores.
- Explore supporting evidence quotations.
- Trace claims to their cited sources.

### Research History

- Save completed research sessions locally.
- Revisit previous reports.
- Export saved sessions.
- Delete stored reports.

### ML Benchmark Dashboard

Interactive visualizations of:

- SciFact retrieval performance.
- Training and validation loss.
- CPU and GPU inference throughput.
- FP16 and FP32 inference latency.
- Peak allocated GPU memory.
- Baseline and optimized research quality.

### Backend Health

Local diagnostic checks for:

- PyTorch installation.
- CUDA availability.
- Model precision and device configuration.
- Fine-tuned checkpoint availability.
- Ollama connectivity.
- LangGraph compilation.
- Tavily API key configuration.

### Offline Demo

The offline demo provides synthetic research data to demonstrate the UI without consuming web search credits or running LLM inference.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| GPU Computing | NVIDIA CUDA |
| Transformers | Hugging Face Transformers |
| Embeddings | Sentence Transformers |
| Agent Orchestration | LangGraph |
| Local LLM | Ollama, Qwen 2.5 3B |
| Dense Retrieval | FAISS |
| Sparse Retrieval | BM25 |
| Ranking | RRF, MiniLM Cross-Encoder |
| Web Research | Tavily |
| Frontend | Streamlit |
| Visualization | Plotly, Matplotlib |
| Evaluation | SciFact, BEIR |
| Testing | Python unittest, unittest.mock |

---

## Project Structure

```text
DeepResearchAI/
├── agents/
│   ├── planner.py
│   ├── researcher.py
│   ├── analyzer.py
│   ├── verifier.py
│   └── reflection.py
│
├── core/
│   ├── config.py
│   └── llm.py
│
├── retrieval/
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── bm25.py
│   ├── hybrid.py
│   ├── reranker.py
│   ├── source_quality.py
│   └── pipeline.py
│
├── workflows/
│   ├── graph.py
│   └── state.py
│
├── tools/
│   └── web_search.py
│
├── training/
│   ├── download_dataset.py
│   ├── dataset.py
│   ├── prepare_pairs.py
│   ├── baseline.py
│   └── train.py
│
├── evaluation/
│   ├── metrics.py
│   ├── scifact_benchmark.py
│   ├── gpu_benchmark.py
│   ├── precision_benchmark.py
│   ├── research_dataset.py
│   ├── rag_evaluator.py
│   ├── research_benchmark.py
│   ├── plot_research_results.py
│   └── results/
│
├── models/
│   └── finetuned-reranker/
│
├── data/
│   ├── scifact/
│   └── processed/
│
├── .streamlit/
│   └── config.toml
│
├── app.py
├── ui_backend.py
├── main.py
├── test_planner.py
├── test_source_quality.py
├── test_search_reliability.py
├── test_citation_grounding.py
├── test_ui_backend.py
├── requirements.txt
├── requirements-ui.txt
├── UI_SETUP.md
└── README.md
```

Local datasets, model checkpoints, API keys, virtual environments, and private research history are excluded from version control.

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/AhmedSabz/DeepResearchAI.git
cd DeepResearchAI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-ui.txt
```

### 4. Install Ollama

Download Ollama from:

https://ollama.com/download

Download the local language model:

```bash
ollama pull qwen2.5:3b
```

Ensure Ollama is running before executing live research.

### 5. Configure Environment Variables

Create a `.env` file in the project root:

```ini
TAVILY_API_KEY=your_api_key_here

RERANKER_DEVICE=auto
RERANKER_PRECISION=fp32
RERANKER_BATCH_SIZE=8
```

Obtain a Tavily API key from:

https://tavily.com/

Never commit API keys or `.env` files to version control.

### Optional GPU Configuration

For systems with compatible NVIDIA hardware and a CUDA-enabled PyTorch installation:

```ini
RERANKER_DEVICE=cuda
RERANKER_PRECISION=fp16
RERANKER_BATCH_SIZE=32
```

Verify CUDA availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

GPU acceleration is optional. The application also supports CPU execution.

---

## Running DeepResearch AI

### Web Application

```bash
python -m streamlit run app.py
```

Open:

http://localhost:8501

Select **Load Offline UI Demo** to explore the interface without making live research requests.

For live research, enter a question and select the desired number of research rounds.

### Command-Line Application

```bash
python main.py
```

Example question:

```text
Compare data parallelism, tensor parallelism, and pipeline
parallelism in distributed deep learning.
```

### Additional Research Questions

- How does mixed-precision training improve transformer performance?
- How does RAG reduce hallucinations in large language models?
- Compare dense retrieval and BM25 sparse retrieval.
- How do quantization and knowledge distillation reduce inference costs?
- What are the computational trade-offs of different attention mechanisms?

---

## Reproducing Model Training

Download the SciFact dataset:

```bash
python -m training.download_dataset
```

Generate training and validation pairs:

```bash
python -m training.prepare_pairs
```

Evaluate the pretrained cross-encoder:

```bash
python -m training.baseline
```

Fine-tune the cross-encoder:

```bash
python -m training.train
```

The fine-tuned checkpoint is stored locally under:

```text
models/finetuned-reranker/
```

If the local fine-tuned checkpoint is unavailable, the application falls back to the pretrained cross-encoder.

Reproducing the fine-tuned model requires downloading the dataset and running the training pipeline.

GPU training benchmarks were conducted on an NVIDIA T4. Training time and performance may vary across hardware configurations.

---

## Reproducing Benchmarks

### SciFact Retrieval Benchmark

```bash
python -m evaluation.scifact_benchmark
```

### GPU Inference Benchmark

```bash
python -m evaluation.gpu_benchmark
```

### FP16 Precision Validation

```bash
python -m evaluation.precision_benchmark
```

### End-to-End Research Benchmark

```bash
python -m evaluation.research_benchmark
```

For a smaller smoke test:

```bash
python -m evaluation.research_benchmark --limit 1
```

### Research Quality Visualizations

```bash
python -m evaluation.plot_research_results
```

Research benchmarking requires a running Ollama instance and Tavily API access. Live searches may consume API credits.

---

## Testing

The project includes automated tests for research planning, source ranking, search reliability, citation grounding, and the UI service layer.

```bash
python test_planner.py
python test_source_quality.py
python test_search_reliability.py
python test_citation_grounding.py
python test_ui_backend.py
```

### Test Coverage

| Test Suite | Test Cases |
|---|---:|
| Research Planner | 7 |
| Source Quality | 6 |
| Search Reliability | 6 |
| Citation Grounding | 6 |
| UI Backend | 6 |
| Total | 31 |

Test cases cover:

- Research state initialization.
- Invalid input handling.
- Query limits and deduplication.
- Source credibility scoring.
- Domain diversification.
- Search retries and failure recovery.
- URL normalization.
- Quotation validation.
- Invalid citation rejection.
- Malformed JSON handling.
- Deterministic report generation.
- Mocked graph streaming.
- Research history persistence.
- Report exports.
- Offline demo isolation.

Mocked tests validate implementation behavior without consuming web search credits.

---

## Engineering Concepts Demonstrated

- Autonomous agentic AI.
- Multi-agent orchestration.
- Retrieval-augmented generation.
- Information retrieval.
- Dense and sparse retrieval.
- Vector similarity search.
- Transformer fine-tuning.
- Hard-negative mining.
- Cross-encoder reranking.
- CUDA programming through PyTorch.
- Mixed-precision training and inference.
- GPU performance profiling.
- Evidence grounding.
- Persistent workflow state.
- Conditional graph routing.
- Fault-tolerant API integration.
- Interactive ML visualization.
- Automated software testing.

---

## Limitations

DeepResearch AI is an experimental AI/ML research prototype rather than a production-grade research service.

- LLM-based verification can produce inconsistent semantic judgments.
- Quotation matching does not guarantee that a passage logically supports a claim.
- Domain-based credibility scores do not guarantee source accuracy.
- Research quality varies across questions.
- Semantic duplicate claims may remain in generated reports.
- Small local language models may generate malformed responses or fail during inference.
- CPU-based research execution may take several minutes.
- The stricter verification workflow showed regressions in the end-to-end research benchmark.
- Research history is stored locally in plaintext.
- Historical GPU benchmarks do not represent current machine performance.
- The web application is designed for local usage rather than public multi-user deployment.

---

## References

- LangGraph: https://github.com/langchain-ai/langgraph
- PyTorch: https://pytorch.org/
- Hugging Face: https://huggingface.co/
- FAISS: https://github.com/facebookresearch/faiss
- BEIR: https://github.com/beir-cellar/beir
- SciFact: https://github.com/allenai/scifact
- Ollama: https://ollama.com/
- Tavily: https://tavily.com/
- Streamlit: https://streamlit.io/

---

## Author

**Ahmed Sabzwari**

M.S. Computer Engineering — San José State University

GitHub: https://github.com/AhmedSabz

---

**DeepResearch AI — Autonomous Research, Hybrid Retrieval, and GPU-Optimized Transformer Inference.**
