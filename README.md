# DeepResearch AI

### Autonomous Multi-Agent Research System with GPU-Optimized Hybrid RAG

DeepResearch AI transforms complex research questions into evidence-grounded reports using autonomous AI agents, hybrid retrieval, fine-tuned transformers, iterative claim verification, and deterministic citation generation.

Built with Python, PyTorch, CUDA, LangGraph, FAISS, Hugging Face, Ollama, and Streamlit.

## Table of Contents

- [Key Results](#key-results)
- [Features](#features)
- [Architecture](#architecture)
- [Model Training](#model-training)
- [Benchmarks](#benchmarks)
- [Interactive Dashboard](#interactive-dashboard)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Testing](#testing)
- [Limitations](#limitations)
- [Author](#author)

## Key Results

| Metric | Result |
|---|---:|
| SciFact Recall@10 | **83.28%** |
| MRR@10 Improvement | **7.33%** |
| NDCG@10 Improvement | **5.93%** |
| GPU FP16 Inference Speedup | **4.09x** |
| Peak GPU Memory Reduction | **47.27%** |
| GPU Inference Throughput | **2,077 pairs/sec** |
| Fine-Tuning Training Pairs | **4,175** |

Retrieval improvements are measured against the pretrained cross-encoder. GPU speedup and memory reduction are measured against GPU FP32 on an NVIDIA T4 at batch size 32.

## Features

### Agentic AI

- Autonomous research planning and question decomposition.
- LangGraph-based multi-agent orchestration.
- Iterative research, reflection, and knowledge gap detection.
- Quotation-backed claim verification.
- Deterministic citation generation and evidence retention.

### Hybrid RAG

- Dense retrieval using transformer embeddings and FAISS.
- Sparse retrieval using BM25.
- Reciprocal Rank Fusion (RRF).
- Fine-tuned MiniLM cross-encoder reranking.
- Source credibility scoring and domain diversification.

### ML Engineering

- PyTorch transformer fine-tuning with hard-negative mining.
- CUDA-accelerated mixed-precision training and inference.
- Batched inference and GPU memory profiling.
- CPU/GPU device selection.
- Retrieval, inference, and research quality benchmarking.

### Web Application

- Interactive Streamlit research workspace.
- Live agent execution tracking.
- Research reports and evidence explorer.
- Saved research history.
- Markdown and JSON exports.
- Interactive ML benchmark dashboard.
- Backend diagnostics and offline demonstration.

## Architecture

```mermaid
flowchart TD
    UI[Streamlit Dashboard] --> P[Planning Agent]
    P --> R[Research Agent]
    R --> W[Tavily Web Search]
    W --> D[Document Chunking]

    D --> BM[BM25]
    D --> FA[FAISS]

    BM --> RRF[Reciprocal Rank Fusion]
    FA --> RRF

    RRF --> CE[Fine-Tuned MiniLM Reranker]
    CE --> SQ[Source Quality Scoring]
    SQ --> E[Evidence Retention]

    E --> A[Analysis Agent]
    A --> V[Verification Agent]
    V --> C{Sufficient Evidence or Stop Condition?}

    C -->|Continue Research| REF[Reflection Agent]
    REF --> R

    C -->|Generate Report| G[Citation-Grounded Report]
    G --> UI
```

### Research Pipeline

1. **Plan:** Decompose the question into focused search queries.
2. **Research:** Retrieve and deduplicate web sources.
3. **Retrieve:** Combine dense and sparse retrieval with RRF.
4. **Rerank:** Score evidence using a fine-tuned cross-encoder.
5. **Analyze:** Extract factual claims and identify knowledge gaps.
6. **Verify:** Evaluate claims and validate supporting quotations.
7. **Reflect:** Conduct additional research when necessary.
8. **Generate:** Assemble accepted findings into a citation-grounded report.

## Model Training

Fine-tuned `cross-encoder/ms-marco-MiniLM-L6-v2` using the SciFact dataset from BEIR.

### Dataset

| Property | Count |
|---|---:|
| Corpus Documents | 5,183 |
| Training Queries | 728 |
| Validation Queries | 81 |
| Held-Out Test Queries | 300 |
| Positive Training Pairs | 835 |
| Hard Negative Pairs | 2,505 |
| Random Negative Pairs | 835 |
| Total Training Pairs | 4,175 |
| Validation Pairs | 420 |

### Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| GPU | NVIDIA T4 |
| Precision | FP16 Mixed Precision |
| Optimizer | AdamW |
| Learning Rate | 2e-5 |
| Batch Size | 16 |
| Epochs | 3 |
| Maximum Sequence Length | 256 |
| Loss Function | BCEWithLogitsLoss |

Hard negatives were mined using BM25 and FAISS. Training used automatic mixed precision, gradient scaling, learning rate warmup, gradient clipping, and validation-based checkpoint selection.

### Training Results

| Epoch | Training Loss | Validation Loss |
|---:|---:|---:|
| 1 | 0.4978 | 0.3570 |
| 2 | 0.3466 | 0.3278 |
| 3 | 0.3001 | 0.3251 |

- **39.71% reduction in training loss**
- **8.94% reduction in validation loss**

## Benchmarks

### Retrieval Performance

Evaluated on 300 held-out SciFact queries across 5,183 documents.

| Method | Recall@10 | MRR@10 | NDCG@10 |
|---|---:|---:|---:|
| BM25 | 0.7740 | 0.6186 | 0.6519 |
| FAISS | 0.7833 | 0.6047 | 0.6451 |
| Hybrid RRF | 0.8242 | 0.6497 | 0.6878 |
| Pretrained Reranker | 0.8189 | 0.6523 | 0.6866 |
| **Fine-Tuned Reranker** | **0.8328** | **0.7001** | **0.7273** |

Fine-tuning improved MRR@10 by **7.33%** and NDCG@10 by **5.93%** relative to the pretrained reranker.

This benchmark predates the addition of source credibility heuristics.

### GPU Inference Performance

NVIDIA T4, batch size 32, sequence length 256.

| Execution | Latency | Throughput | GPU Memory |
|---|---:|---:|---:|
| CPU FP32 | 2,382.89 ms | 13.43 pairs/s | N/A |
| GPU FP32 | 63.08 ms | 507.28 pairs/s | 226.97 MiB |
| **GPU FP16** | **15.41 ms** | **2,076.92 pairs/s** | **119.68 MiB** |

FP16 inference achieved:

- **4.09x speedup** over GPU FP32.
- **47.27% lower peak allocated GPU memory.**
- **154.66x higher throughput** than the measured CPU FP32 configuration.
- Identical FP32 and FP16 retrieval metrics on the validation evaluation.

These measurements represent transformer forward-pass performance, not end-to-end research latency.

### Research Quality

| Metric | Baseline | Optimized |
|---|---:|---:|
| Faithfulness | 81.25% | 56.25% |
| Relevance | 70.00% | 56.25% |
| Completeness | 70.00% | 56.25% |
| Citation Correctness | 60.00% | 41.67% |
| Citation Validity | 100.00% | 75.00% |
| Mean Research Latency | 735.90 s | 639.61 s |

The optimized workflow introduced stricter evidence validation and reliability safeguards but showed regressions in semantic research quality.

Both runs used five questions, with differing numbers of successful evaluations. Semantic scores are LLM-based judgments rather than independently verified factual accuracy.

Benchmark scripts and results are located in `evaluation/`.

## Interactive Dashboard

The Streamlit application provides four pages:

| Page | Functionality |
|---|---|
| Research | Execute research and track agent activity |
| History | Save, revisit, export, and delete reports |
| Benchmarks | Visualize retrieval, training, and GPU performance |
| Backend Health | Inspect model configuration and backend availability |

The offline demonstration uses synthetic evidence and requires no LLM inference or web search requests.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Deep Learning | PyTorch |
| GPU Computing | NVIDIA CUDA |
| Transformers | Hugging Face |
| Orchestration | LangGraph |
| Local LLM | Ollama, Qwen 2.5 3B |
| Dense Retrieval | FAISS, Sentence Transformers |
| Sparse Retrieval | BM25 |
| Web Search | Tavily |
| Frontend | Streamlit |
| Visualization | Plotly, Matplotlib |
| Evaluation | SciFact, BEIR |

## Project Structure

```text
DeepResearchAI/
├── agents/          # Planning, research, analysis and verification
├── core/            # LLM and model configuration
├── retrieval/       # Hybrid RAG and cross-encoder reranking
├── workflows/       # LangGraph orchestration and state
├── tools/           # Web search integration
├── training/        # Dataset preparation and fine-tuning
├── evaluation/      # Benchmarks and experimental results
├── models/          # Local model checkpoints
├── data/            # Local datasets
├── .streamlit/      # UI configuration
├── app.py           # Streamlit frontend
├── ui_backend.py    # Research service layer
├── main.py          # CLI entry point
├── test_*.py        # Automated tests
├── requirements.txt
├── requirements-ui.txt
├── UI_SETUP.md
└── README.md
```

## Getting Started

### 1. Clone and Install

```bash
git clone https://github.com/AhmedSabz/DeepResearchAI.git
cd DeepResearchAI

python -m venv .venv
```

Activate the environment.

**Windows:**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-ui.txt
```

### 2. Configure Ollama

Install [Ollama](https://ollama.com/download) and download the language model:

```bash
ollama pull qwen2.5:3b
```

### 3. Configure Environment

Create a `.env` file with your [Tavily](https://tavily.com/) API key:

```ini
TAVILY_API_KEY=your_api_key_here
RERANKER_DEVICE=auto
RERANKER_PRECISION=fp32
RERANKER_BATCH_SIZE=8
```

For a compatible NVIDIA GPU with CUDA-enabled PyTorch:

```ini
RERANKER_DEVICE=cuda
RERANKER_PRECISION=fp16
RERANKER_BATCH_SIZE=32
```

GPU acceleration is optional.

The application falls back to the pretrained reranker if the local fine-tuned checkpoint is unavailable.

### 4. Launch Application

```bash
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501).

Alternatively, run the command-line application:

```bash
python main.py
```

### Example Research Questions

- How does mixed-precision training accelerate transformers?
- Compare dense retrieval and BM25 for RAG.
- How does retrieval-augmented generation reduce hallucinations?
- Compare data, tensor, and pipeline parallelism.

### Reproduce Training

```bash
python -m training.download_dataset
python -m training.prepare_pairs
python -m training.train
```

### Reproduce Benchmarks

```bash
python -m evaluation.scifact_benchmark
python -m evaluation.gpu_benchmark
python -m evaluation.precision_benchmark
python -m evaluation.research_benchmark
```

Live research requires Ollama and Tavily API access. GPU benchmarks require compatible CUDA hardware.

## Testing

The project includes 31 test cases covering:

- Research planning and query deduplication.
- Source ranking and diversification.
- Search retries and error handling.
- Quotation validation and citation grounding.
- UI backend integration and report persistence.

Run the test suite:

```bash
python -m unittest discover -p "test_*.py" -v
```
<img width="1856" height="1142" alt="image" src="https://github.com/user-attachments/assets/823db5e0-9757-40f9-be0a-85452f459c0b" />
<img width="1505" height="755" alt="image" src="https://github.com/user-attachments/assets/44a563bb-aedf-4360-89ee-f1e2a00c6471" />
<img width="1850" height="1005" alt="image" src="https://github.com/user-attachments/assets/b5914db4-5061-4d0b-9871-cd85c10752e7" />
<img width="1877" height="1030" alt="image" src="https://github.com/user-attachments/assets/25f4c01d-3095-4e4f-9e60-5b912643c27c" />
<img width="1855" height="992" alt="image" src="https://github.com/user-attachments/assets/5aa4c7b1-1ace-465b-9cf4-25192a736c22" />
<img width="1867" height="1027" alt="image" src="https://github.com/user-attachments/assets/20f1e66e-931c-49d1-86cb-ee97eff0f042" />



## Limitations

- LLM-based claim verification does not guarantee factual accuracy.
- Source credibility scores are heuristic.
- Research quality varies across questions.
- Local LLM inference can be slow on CPU.
- End-to-end research quality requires further improvement.
- Research history is stored locally in plaintext.
- The application is designed for local use, not production deployment.

## Author

**Ahmed Sabzwari**

M.S. Computer Engineering | San José State University

[GitHub](https://github.com/AhmedSabz)
