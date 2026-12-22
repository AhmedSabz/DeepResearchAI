# DeepResearch AI

### Autonomous Multi-Agent Research System | GPU-Optimized Hybrid RAG

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?logo=nvidia&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-blue)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-orange)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)
![FP16](https://img.shields.io/badge/Inference-FP16-green)

DeepResearch AI is an autonomous multi-agent research system that transforms complex questions into evidence-grounded reports through hybrid retrieval-augmented generation (RAG), transformer fine-tuning, iterative claim verification, and deterministic citation generation.

The platform combines **agentic AI, machine learning, information retrieval, GPU computing, and ML infrastructure** with an interactive Streamlit application.

<p align="center">
  <a href="#application">Application</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#model-training">Model Training</a> •
  <a href="#benchmarks">Benchmarks</a> •
  <a href="#getting-started">Getting Started</a>
</p>

---

## Key Results

| Achievement | Result |
|---|---:|
| SciFact Recall@10 | **83.28%** |
| MRR@10 Improvement | **+7.33%** |
| NDCG@10 Improvement | **+5.93%** |
| GPU FP16 Inference Speedup | **4.09x** |
| Peak GPU Memory Reduction | **47.27%** |
| GPU Inference Throughput | **2,077 pairs/sec** |
| Training Loss Reduction | **39.71%** |
| Fine-Tuning Training Pairs | 4,175 |
| Scientific Document Corpus | 5,183 |
| Held-Out Test Queries | 300 |

Retrieval improvements are measured against the pretrained cross-encoder. GPU speedup and memory reduction are measured against GPU FP32 on an NVIDIA T4 at batch size 32.

---

## Application

DeepResearch AI provides an interactive Streamlit dashboard connected directly to its LangGraph research backend.

<p align="center">
  <img src="https://github.com/user-attachments/assets/823db5e0-9757-40f9-be0a-85452f459c0b" width="95%" alt="DeepResearch AI application">
</p>

### Dashboard Capabilities

| Component | Functionality |
|---|---|
| Research Workspace | Submit questions and configure research iterations |
| Agent Activity | Track completed research workflow stages |
| Report Viewer | View evidence-grounded findings and citations |
| Evidence Explorer | Inspect retrieved passages and supporting quotations |
| Research History | Save, revisit, export, and delete research sessions |
| ML Benchmarks | Visualize retrieval, training, and GPU performance |
| Backend Health | Inspect Ollama, PyTorch, CUDA, and model configuration |
| Offline Demo | Explore the interface without live API requests |

Reports can be exported in Markdown and JSON formats.

<details>
<summary><b>View Additional Application Screenshots</b></summary>

<br>

<p align="center">
  <img src="https://github.com/user-attachments/assets/44a563bb-aedf-4360-89ee-f1e2a00c6471" width="95%" alt="DeepResearch AI screenshot 2">
</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/b5914db4-5061-4d0b-9871-cd85c10752e7" width="95%" alt="DeepResearch AI screenshot 3">
</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/25f4c01d-3095-4e4f-9e60-5b912643c27c" width="95%" alt="DeepResearch AI screenshot 4">
</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/5aa4c7b1-1ace-465b-9cf4-25192a736c22" width="95%" alt="DeepResearch AI screenshot 5">
</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/20f1e66e-931c-49d1-86cb-ee97eff0f042" width="95%" alt="DeepResearch AI screenshot 6">
</p>

</details>

---

## Features

### Autonomous AI

- LangGraph-based multi-agent orchestration.
- Research planning and question decomposition.
- Iterative research and knowledge gap detection.
- Quotation-backed claim verification.
- Persistent evidence retention and deterministic citations.
- Bounded research execution and reflection.

### Hybrid Information Retrieval

- Transformer embeddings and FAISS dense retrieval.
- BM25 sparse keyword retrieval.
- Reciprocal Rank Fusion (RRF).
- Fine-tuned MiniLM cross-encoder reranking.
- Source credibility scoring and domain diversification.

### Machine Learning and GPU Computing

- Supervised transformer fine-tuning using PyTorch.
- BM25 and FAISS hard-negative mining.
- CUDA-accelerated FP16 mixed-precision training.
- Batched transformer inference.
- CPU/GPU device selection.
- GPU latency, throughput, and memory profiling.

### Software Engineering

- Interactive Streamlit frontend.
- Modular research backend.
- Search retries and failure handling.
- Automated testing.
- Local research persistence and report exports.

---

## Architecture

```mermaid
flowchart TD
    U[Streamlit Dashboard / CLI] --> P[Planning Agent]
    P --> R[Research Agent]
    R --> W[Tavily Web Search]
    W --> D[Document Chunking]

    D --> F[FAISS Dense Retrieval]
    D --> B[BM25 Sparse Retrieval]

    F --> H[Reciprocal Rank Fusion]
    B --> H

    H --> C[Fine-Tuned MiniLM Cross-Encoder]
    C --> S[Source Quality Scoring]
    S --> E[Evidence Retention]

    E --> A[Analysis Agent]
    A --> V[Verification Agent]
    V --> Q{Sufficient Evidence or Stop Condition?}

    Q -->|Continue Research| REF[Reflection Agent]
    REF --> R

    Q -->|Generate Report| G[Citation-Grounded Report]

    G --> UI[Report Viewer]
    G --> HI[Research History]
    G --> EX[Markdown / JSON Export]
```

### Research Workflow

| Stage | Responsibility |
|---|---|
| Planning | Decompose research questions into focused search queries |
| Research | Retrieve and deduplicate web sources |
| Retrieval | Combine semantic and keyword-based document rankings |
| Reranking | Score candidate passages using a fine-tuned cross-encoder |
| Analysis | Extract claims and identify unresolved knowledge gaps |
| Verification | Evaluate claim support and validate quotations |
| Reflection | Generate additional research queries when necessary |
| Reporting | Assemble accepted findings with traceable citations |

### Hybrid RAG Pipeline

```mermaid
flowchart LR
    Q[Query] --> F[FAISS]
    Q --> B[BM25]

    F --> R[Rank Fusion]
    B --> R

    R --> C[MiniLM Reranker]
    C --> S[Source Scoring]
    S --> E[Ranked Evidence]
```

Dense retrieval captures semantic relationships, while BM25 captures exact technical terminology. Reciprocal Rank Fusion combines their rankings before cross-encoder reranking.

This two-stage architecture balances retrieval quality and computational efficiency by restricting expensive transformer inference to a smaller candidate set.

---

## Model Training

The pretrained `cross-encoder/ms-marco-MiniLM-L6-v2` model was fine-tuned on the BEIR SciFact dataset using supervised relevance labels and hard-negative mining.

### Dataset

| Component | Count |
|---|---:|
| Scientific Documents | 5,183 |
| Training Queries | 728 |
| Validation Queries | 81 |
| Held-Out Test Queries | 300 |
| Positive Training Pairs | 835 |
| Hard Negative Pairs | 2,505 |
| Random Negative Pairs | 835 |
| Total Training Pairs | 4,175 |
| Validation Pairs | 420 |

Training, validation, and test queries are disjoint.

### Training Pipeline

```mermaid
flowchart LR
    A[SciFact Dataset] --> B[Dataset Splitting]
    B --> C[Hard-Negative Mining]
    C --> D[Training Pairs]
    D --> E[MiniLM Cross-Encoder]
    E --> F[CUDA AMP Training]
    F --> G[Validation]
    G --> H[Best Checkpoint]
```

<details>
<summary><b>Training Configuration</b></summary>

<br>

| Parameter | Configuration |
|---|---|
| Framework | PyTorch |
| Accelerator | NVIDIA T4 |
| Precision | FP16 Mixed Precision |
| Optimizer | AdamW |
| Learning Rate | 2e-5 |
| Batch Size | 16 |
| Epochs | 3 |
| Maximum Sequence Length | 256 |
| Loss Function | BCEWithLogitsLoss |

Training uses automatic mixed precision, gradient scaling, learning rate warmup, gradient clipping, and validation-based checkpoint selection.

</details>

### Training Results

| Epoch | Training Loss | Validation Loss |
|---:|---:|---:|
| 1 | 0.4978 | 0.3570 |
| 2 | 0.3466 | 0.3278 |
| 3 | **0.3001** | **0.3251** |

- **39.71% reduction in training loss**
- **8.94% reduction in validation loss**

Epoch 3 achieved the lowest validation loss and was selected as the best checkpoint.

---

## Benchmarks

### Retrieval Performance

Evaluated on 300 held-out SciFact queries across 5,183 scientific documents.

| Retrieval Method | Recall@10 | MRR@10 | NDCG@10 |
|---|---:|---:|---:|
| BM25 | 0.7740 | 0.6186 | 0.6519 |
| FAISS | 0.7833 | 0.6047 | 0.6451 |
| Hybrid RRF | 0.8242 | 0.6497 | 0.6878 |
| Pretrained Reranker | 0.8189 | 0.6523 | 0.6866 |
| **Fine-Tuned Reranker** | **0.8328** | **0.7001** | **0.7273** |

The fine-tuned reranker achieved:

- **83.28% Recall@10**
- **7.33% improvement in MRR@10**
- **5.93% improvement in NDCG@10**

Improvements are relative to the pretrained reranker. This benchmark predates the addition of source credibility heuristics.

### GPU Inference Performance

Measured on an NVIDIA T4 using batch size 32 and sequence length 256.

| Execution Mode | Batch Latency | Throughput | Peak GPU Memory |
|---|---:|---:|---:|
| CPU FP32 | 2,382.89 ms | 13.43 pairs/s | N/A |
| CUDA FP32 | 63.08 ms | 507.28 pairs/s | 226.97 MiB |
| **CUDA FP16** | **15.41 ms** | **2,076.92 pairs/s** | **119.68 MiB** |

#### FP16 Optimization Results

| Metric | Improvement |
|---|---:|
| Speedup over CUDA FP32 | **4.09x** |
| Throughput ratio vs. measured CPU FP32 | **154.66x** |
| Peak GPU Memory Reduction | **47.27%** |
| Batch Latency Reduction | **75.58%** |

FP16 and FP32 inference also achieved identical retrieval metrics on the validation evaluation.

These benchmarks isolate transformer forward-pass execution and do not represent end-to-end research latency.

### End-to-End Research Quality

<details>
<summary><b>Baseline vs. Optimized Research Workflow</b></summary>

<br>

| Metric | Baseline | Optimized |
|---|---:|---:|
| Faithfulness | 81.25% | 56.25% |
| Relevance | 70.00% | 56.25% |
| Completeness | 70.00% | 56.25% |
| Citation Correctness | 60.00% | 41.67% |
| Citation Validity | 100.00% | 75.00% |
| Mean Research Latency | 735.90 s | 639.61 s |

The optimized workflow introduced stricter evidence validation and reliability safeguards but showed regressions in semantic research quality.

Both evaluations used five research questions, with differing numbers of successful evaluations. Semantic scores represent LLM-based judgments rather than independently verified factual accuracy.

</details>

Benchmark scripts and experimental results are available in [`evaluation/`](evaluation/).

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| GPU Computing | NVIDIA CUDA, FP16 |
| Transformers | Hugging Face, Sentence Transformers |
| Agent Orchestration | LangGraph |
| Local LLM | Ollama, Qwen 2.5 3B |
| Information Retrieval | FAISS, BM25, RRF |
| Web Research | Tavily |
| Frontend | Streamlit |
| Visualization | Plotly, Matplotlib |
| Evaluation | BEIR, SciFact |
| Testing | Python unittest |

---

## Project Structure

```text
DeepResearchAI/
├── agents/              # Autonomous research agents
├── core/                # LLM and model configuration
├── retrieval/           # Hybrid RAG and reranking
├── workflows/           # LangGraph orchestration
├── tools/               # Web search integration
├── training/            # Dataset preparation and fine-tuning
├── evaluation/          # Benchmarks and experimental results
├── models/              # Local trained checkpoints
├── data/                # Local datasets
├── .streamlit/          # UI configuration
├── app.py               # Streamlit frontend
├── ui_backend.py        # Research service layer
├── main.py              # CLI application
├── test_*.py            # Automated tests
├── requirements.txt
├── requirements-ui.txt
├── UI_SETUP.md
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.12
- Git
- Ollama
- Tavily API key
- NVIDIA GPU and CUDA-enabled PyTorch (optional)

### 1. Clone Repository

```bash
git clone https://github.com/AhmedSabz/DeepResearchAI.git
cd DeepResearchAI
```

### 2. Create Virtual Environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-ui.txt
```

### 4. Configure Ollama

Install [Ollama](https://ollama.com/download) and download the local language model:

```bash
ollama pull qwen2.5:3b
```

Ensure Ollama is running before starting live research.

### 5. Configure Environment

Create a `.env` file in the project root:

```ini
TAVILY_API_KEY=your_api_key_here

RERANKER_DEVICE=auto
RERANKER_PRECISION=fp32
RERANKER_BATCH_SIZE=8
```

Obtain an API key from [Tavily](https://tavily.com/).

<details>
<summary><b>Optional NVIDIA GPU Configuration</b></summary>

<br>

For compatible NVIDIA hardware and CUDA-enabled PyTorch:

```ini
RERANKER_DEVICE=cuda
RERANKER_PRECISION=fp16
RERANKER_BATCH_SIZE=32
```

Verify CUDA availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

GPU acceleration is optional. The application also supports CPU inference.

</details>

The application falls back to the pretrained cross-encoder if the local fine-tuned checkpoint is unavailable.

### 6. Launch Application

```bash
python -m streamlit run app.py
```

Open **http://localhost:8501**.

Select **Load Offline UI Demo** to explore the interface using synthetic data without running live research.

Alternatively, launch the command-line application:

```bash
python main.py
```

### Example Research Questions

- How does mixed-precision training accelerate transformers?
- Compare dense retrieval and BM25 for RAG.
- How does RAG reduce hallucinations in LLMs?
- Compare data, tensor, and pipeline parallelism.

---

## Reproducing Experiments

<details>
<summary><b>Model Training</b></summary>

<br>

```bash
python -m training.download_dataset
python -m training.prepare_pairs
python -m training.train
```

The trained checkpoint is saved to:

```text
models/finetuned-reranker/
```

</details>

<details>
<summary><b>Retrieval and GPU Benchmarks</b></summary>

<br>

```bash
python -m evaluation.scifact_benchmark
python -m evaluation.gpu_benchmark
python -m evaluation.precision_benchmark
```

GPU benchmarks require compatible CUDA hardware.

</details>

<details>
<summary><b>End-to-End Research Evaluation</b></summary>

<br>

```bash
python -m evaluation.research_benchmark
```

Requires a running Ollama instance and Tavily API access.

</details>

---

## Testing

The project includes 31 automated test cases covering:

- Research planning and query deduplication.
- Source ranking and diversification.
- Search retries and failure handling.
- Quotation validation and citation grounding.
- UI backend integration and report persistence.

Run the test suite:

```bash
python -m unittest discover -p "test_*.py" -v
```

---

## Limitations

- LLM-based claim verification does not guarantee factual accuracy.
- Source credibility scores are heuristic.
- Research quality varies across questions.
- End-to-end semantic verification requires further improvement.
- Local LLM inference can be slow on CPU.
- Historical GPU benchmarks do not represent complete application latency.
- Research history is stored locally in plaintext.
- The application is designed for local use, not production deployment.

---

## Author

**Ahmed Sabzwari**

M.S. Computer Engineering | San José State University

AI/ML Engineering · ML Infrastructure · GPU Computing · Software Engineering

[GitHub](https://github.com/AhmedSabz)

---

<p align="center">
  <b>DeepResearch AI</b><br>
  Autonomous Research · Hybrid Retrieval · GPU-Optimized Inference
</p>
