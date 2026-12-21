# DeepResearch AI
### Autonomous Multi-Agent Research System

DeepResearch AI is an end-to-end autonomous research system that leverages large language models, multi-agent orchestration, hybrid Retrieval-Augmented Generation (RAG), and fine-tuned transformer models to conduct independent research and generate evidence-grounded reports with citations.

Unlike traditional LLM applications, DeepResearch AI autonomously decomposes complex research questions, retrieves relevant information, evaluates evidence, verifies factual claims, and iteratively conducts additional research when insufficient evidence is identified.

The system utilizes locally hosted open-weight language models and open-source machine learning frameworks, eliminating the need for paid LLM APIs.

---

## Features

- **Autonomous Research Planning:** Decomposes complex research questions into targeted search queries.
- **Multi-Agent Architecture:** Specialized agents for planning, research, analysis, verification, reflection, and report generation.
- **Hybrid RAG:** Combines dense semantic retrieval and sparse keyword retrieval.
- **Semantic Search:** Generates transformer-based embeddings and performs FAISS vector similarity search.
- **BM25 Retrieval:** Implements statistical keyword-based document ranking.
- **Reciprocal Rank Fusion:** Combines dense and sparse retrieval rankings.
- **Cross-Encoder Reranking:** Uses transformer-based relevance scoring to improve document ranking.
- **Transformer Fine-Tuning:** Adapts a pretrained MiniLM cross-encoder using supervised learning and hard-negative mining.
- **CUDA Acceleration:** Leverages NVIDIA GPUs for model training, batch inference, and performance benchmarking.
- **Autonomous Self-Correction:** Identifies knowledge gaps and generates follow-up research queries.
- **Claim Verification:** Evaluates factual claims against retrieved evidence.
- **ML Evaluation:** Benchmarks retrieval quality, citation correctness, inference latency, and faithfulness.
- **Local LLM Inference:** Runs open-weight language models through Ollama.
- **Production Application:** Provides a FastAPI backend, Streamlit frontend, and Docker-based containerization.

---

## System Architecture

```mermaid
flowchart TD
    A[User Research Question] --> B[Planning Agent]
    B --> C[Research Agent]
    C --> D[Web Search]
    D --> E[Document Chunking]

    E --> F[FAISS Dense Retrieval]
    E --> G[BM25 Sparse Retrieval]

    F --> H[Reciprocal Rank Fusion]
    G --> H

    H --> I[Fine-Tuned Cross-Encoder]
    I --> J[Evidence Analysis Agent]
    J --> K[Claim Verification Agent]

    K --> L{Sufficient Evidence?}

    L -->|No - Budget Remaining| M[Reflection Agent]
    M --> C

    L -->|Yes or Budget Exhausted| N[Report Generation Agent]

    N --> O[Research Report with Citations]
```

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | PyTorch, NumPy |
| Natural Language Processing | Hugging Face, Sentence Transformers |
| Large Language Models | Qwen, Ollama |
| Agent Orchestration | LangGraph |
| Dense Retrieval | FAISS |
| Sparse Retrieval | BM25 |
| Ranking Fusion | Reciprocal Rank Fusion |
| Reranking | MiniLM Cross-Encoder |
| GPU Computing | NVIDIA CUDA |
| Web Search | Tavily |
| Experiment Tracking | MLflow |
| Evaluation | RAGAS, Custom Ranking Metrics |
| Backend | FastAPI |
| Frontend | Streamlit |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Training Environment | Google Colab / NVIDIA GPU |

---

## Multi-Agent Research Workflow

### 1. Planning Agent

Analyzes the user's research question and autonomously generates focused search queries using structured LLM outputs.

### 2. Research Agent

Executes web searches, collects relevant documents, eliminates duplicate sources, and accumulates evidence across research iterations.

### 3. Retrieval Pipeline

Processes retrieved documents through:

- Document chunking
- Transformer-based embedding generation
- FAISS similarity search
- BM25 keyword retrieval
- Reciprocal Rank Fusion
- Cross-encoder reranking

The highest-ranked passages are passed to the evidence analysis agent.

### 4. Evidence Analysis Agent

Extracts factual claims from retrieved documents and identifies missing information relevant to the original research question.

### 5. Claim Verification Agent

Evaluates proposed claims against retrieved evidence and associates supported claims with source citations.

### 6. Reflection Agent

Generates additional research queries when unsupported claims or unresolved knowledge gaps remain.

### 7. Report Generation Agent

Synthesizes supported findings into a structured research report containing citations, conclusions, and acknowledged limitations.

---

## Hybrid Retrieval Pipeline

DeepResearch AI implements a two-stage retrieval architecture that balances retrieval relevance with computational efficiency.

### Dense Retrieval

Uses the pretrained `all-MiniLM-L6-v2` sentence transformer to generate 384-dimensional normalized document embeddings.

FAISS performs inner-product similarity search, equivalent to cosine similarity for normalized embeddings.

### Sparse Retrieval

BM25 ranks documents using:

- Term frequency
- Inverse document frequency
- Document length normalization

### Reciprocal Rank Fusion

Combines dense and sparse retrieval rankings without requiring their raw relevance scores to share the same numerical scale.

### Cross-Encoder Reranking

A MiniLM cross-encoder jointly processes query-document pairs and predicts relevance scores.

Unlike a bi-encoder, the cross-encoder enables direct attention between query and document tokens, providing more detailed relevance scoring at a higher computational cost.

---

## Machine Learning Training Pipeline

The system fine-tunes a pretrained transformer-based cross-encoder to improve scientific evidence retrieval.

### Dataset

**BEIR SciFact**

| Dataset Component | Count |
|---|---:|
| Scientific Documents | 5,183 |
| Total Queries | 1,109 |
| Training Queries | 728 |
| Validation Queries | 81 |
| Held-Out Test Queries | 300 |
| Training Pairs | 4,175 |
| Validation Pairs | 420 |

Training and validation queries are separated by query ID to prevent query-level data leakage. The official test split is reserved for final evaluation.

### Hard-Negative Mining

BM25 and FAISS retrieve challenging negative documents that exhibit lexical or semantic similarities to the original query.

The training dataset consists of:

| Example Type | Count | Percentage |
|---|---:|---:|
| Positive Pairs | 835 | 20% |
| Hard Negatives | 2,505 | 60% |
| Random Negatives | 835 | 20% |
| Total | 4,175 | 100% |

This sampling strategy encourages the model to distinguish relevant evidence from superficially similar documents.

Unjudged documents are treated as presumed negatives, which introduces the possibility of false-negative training labels.

### Model Configuration

| Parameter | Configuration |
|---|---|
| Base Model | MS MARCO MiniLM-L6-v2 |
| Architecture | Transformer Cross-Encoder |
| Framework | PyTorch / Hugging Face |
| Training Method | Supervised Fine-Tuning |
| Loss Function | Binary Cross-Entropy with Logits |
| Optimizer | AdamW |
| Hardware | NVIDIA CUDA GPU |
| Precision | FP16 Mixed Precision |
| Random Seed | 42 |

### Training Workflow

```mermaid
flowchart TD
    A[SciFact Dataset] --> B[Train and Validation Split]
    B --> C[BM25 and FAISS Hard-Negative Mining]
    C --> D[Labeled Query-Document Pairs]
    D --> E[Pretrained MiniLM Cross-Encoder]
    E --> F[CUDA-Accelerated Forward Pass]
    F --> G[Binary Cross-Entropy Loss]
    G --> H[Backpropagation]
    H --> I[AdamW Weight Updates]
    I --> J[Validation and Checkpoint Selection]
    J --> K[Fine-Tuned Cross-Encoder]
    K --> L[Held-Out Test Evaluation]
```

---

## Model Evaluation

The evaluation framework compares multiple retrieval configurations using a common corpus and labeled relevance judgments.

### Evaluation Metrics

- **Recall@K:** Proportion of relevant documents successfully retrieved.
- **Precision@K:** Proportion of retrieved results that are relevant.
- **MRR@K:** Mean reciprocal rank of the first relevant result within the top K.
- **NDCG@K:** Measures ranking quality while rewarding relevant documents at higher positions.
- **Faithfulness:** Measures whether generated claims are supported by retrieved evidence.
- **Citation Accuracy:** Measures whether cited sources support associated claims.
- **Inference Latency:** Measures computational response time.
- **Throughput:** Measures the number of examples processed per second.
- **GPU Memory Consumption:** Measures memory requirements during training and inference.

### Preliminary Retrieval Benchmark

The initial retrieval evaluation uses 12 documents and 8 manually labeled queries.

| Retrieval System | Recall@5 | Precision@5 | MRR@5 | NDCG@5 | Latency |
|---|---:|---:|---:|---:|---:|
| BM25 | 1.0000 | 0.2750 | 0.8750 | 0.8977 | 0.33 ms |
| FAISS | 1.0000 | 0.2750 | 1.0000 | 1.0000 | 24.05 ms |
| Hybrid RRF | 1.0000 | 0.2750 | 1.0000 | 1.0000 | 17.83 ms |
| Hybrid + Reranker | 1.0000 | 0.2750 | 1.0000 | 1.0000 | 126.30 ms |

These preliminary results validate the retrieval implementation. Due to the small dataset and observed ceiling effects, they should not be interpreted as evidence of generalizable retrieval performance.

### SciFact Held-Out Benchmark

| Retrieval Configuration | Recall@10 | MRR@10 | NDCG@10 |
|---|---:|---:|---:|
| BM25 | TBD | TBD | TBD |
| FAISS | TBD | TBD | TBD |
| Hybrid RRF | TBD | TBD | TBD |
| Hybrid + Pretrained Cross-Encoder | TBD | TBD | TBD |
| Hybrid + Fine-Tuned Cross-Encoder | TBD | TBD | TBD |

### GPU Performance Benchmark

| Configuration | Latency | Throughput | GPU Memory |
|---|---:|---:|---:|
| CPU Inference | TBD | TBD | N/A |
| CUDA FP32 Inference | TBD | TBD | TBD |
| CUDA FP16 Inference | TBD | TBD | TBD |

Final measurements are reported after reproducible benchmarking on the held-out dataset.

---

## Autonomous Self-Correction

DeepResearch AI implements conditional graph routing using LangGraph.

The verification and analysis agents determine whether additional research is necessary based on:

- Supported claims
- Unsupported claims
- Knowledge gaps
- Previously executed queries
- Remaining research budget

The reflection agent generates targeted follow-up queries when the current evidence is insufficient.

### Research Constraints

| Parameter | Default |
|---|---:|
| Initial Search Queries | 3 |
| Follow-Up Queries | 2 |
| Maximum Research Rounds | 3 |
| Maximum Search Calls | 7 |
| Verification Threshold | 80% |
| Retrieved Passages | 5 |

These constraints prevent unbounded execution and limit computational and API resource consumption.

The internal verification score represents model-judged evidence support rather than independently established factual accuracy.

---

## Repository Structure

```text
DeepResearchAI/
|
+-- agents/
|   +-- planner.py
|   +-- researcher.py
|   +-- analyzer.py
|   +-- verifier.py
|   +-- reflection.py
|
+-- core/
|   +-- llm.py
|
+-- retrieval/
|   +-- chunking.py
|   +-- embeddings.py
|   +-- vector_store.py
|   +-- bm25.py
|   +-- hybrid.py
|   +-- reranker.py
|   +-- pipeline.py
|
+-- training/
|   +-- download_dataset.py
|   +-- dataset.py
|   +-- prepare_pairs.py
|   +-- train.py
|
+-- evaluation/
|   +-- dataset.py
|   +-- metrics.py
|   +-- benchmark.py
|   +-- results/
|
+-- workflows/
|   +-- state.py
|   +-- graph.py
|
+-- tools/
|   +-- web_search.py
|
+-- api/
|   +-- main.py
|
+-- frontend/
|   +-- app.py
|
+-- tests/
+-- notebooks/
+-- docs/
+-- .github/workflows/
+-- .env.example
+-- .gitignore
+-- Dockerfile
+-- docker-compose.yml
+-- requirements.txt
+-- main.py
+-- README.md
```

---

## Installation

### Prerequisites

- Python 3.12
- Git
- Ollama
- Tavily API key
- NVIDIA GPU and CUDA-compatible PyTorch installation for GPU training (optional for CPU inference)

### Clone the Repository

```bash
git clone https://github.com/AhmedSabz/DeepResearchAI.git
cd DeepResearchAI
```

### Create a Virtual Environment

Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure the Local Language Model

Install Ollama from https://ollama.com/

Download the Qwen model:

```bash
ollama pull qwen2.5:3b
```

### Configure Environment Variables

Create a `.env` file in the repository root:

```env
TAVILY_API_KEY=your_api_key
```

Never commit API keys or credentials to version control.

---

## Running the Research Agent

```bash
python main.py
```

Enter a research question:

```text
Compare FP32, FP16, and BF16 precision in transformer training with respect to memory consumption, numerical stability, and computational performance.
```

The system autonomously executes research planning, web search, hybrid retrieval, evidence analysis, claim verification, and report generation.

### Example Output

Illustrative execution trace:

```text
[Planning Agent] Creating research plan...

[Research Agent] Round 1

[Retrieval Node] Performing hybrid retrieval...

[Analysis Agent] Extracting factual claims...

[Verification Agent] Evaluating evidence...

[Decision] Additional research required.

[Reflection Agent] Generating follow-up queries...

[Research Agent] Round 2

[Verification Agent] Evaluating evidence...

[Report Agent] Generating report...
```

The final report includes source citations, supported findings, unresolved knowledge gaps, and research execution statistics.

---

## Training the Reranker

Download the SciFact dataset:

```bash
python -m training.download_dataset
```

Verify the dataset:

```bash
python -m training.dataset
```

Generate training and validation pairs:

```bash
python -m training.prepare_pairs
```

Verify CUDA availability:

```python
import torch

print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
```

Run transformer fine-tuning:

```bash
python -m training.train
```

The trained cross-encoder is saved as a model checkpoint and integrated into the hybrid retrieval pipeline.

---

## Running Evaluation

Execute the retrieval benchmark:

```bash
python -m evaluation.benchmark
```

The evaluation framework measures ranking quality and retrieval latency across multiple retrieval configurations.

Experiment tracking records training configurations, losses, model checkpoints, evaluation metrics, and hardware information to support reproducibility.

---

## Running the Application

### FastAPI Backend

```bash
uvicorn api.main:app --reload
```

### Streamlit Frontend

```bash
streamlit run frontend/app.py
```

### Docker

```bash
docker compose up --build
```

Local model serving must be configured so the application containers can access the Ollama inference service.

---

## Engineering Design Decisions

### Hybrid Retrieval Instead of Dense Retrieval Alone

Dense retrieval captures semantic relationships, while BM25 captures exact technical terminology. Combining both approaches provides complementary retrieval signals.

### Two-Stage Retrieval

Bi-encoders provide efficient candidate retrieval, while cross-encoders perform more detailed relevance scoring on a smaller candidate set.

### Local LLM Inference

Locally hosted open-weight models eliminate per-token API charges and provide control over model selection, quantization, and inference configuration.

### Bounded Autonomous Execution

Research iteration limits, query deduplication, and conditional graph routing prevent indefinite agent execution.

### Modular Architecture

Independent agent, retrieval, training, evaluation, and API modules improve maintainability, extensibility, and testing.

### CUDA-Accelerated Training

GPU acceleration and mixed-precision computation reduce the computational burden of transformer fine-tuning and batch inference.

---

## Limitations

- Local LLM response quality depends on the selected model and available hardware.
- LLM-based claim verification does not guarantee factual correctness.
- Web search availability and quality depend on external search services.
- Unjudged documents may introduce false negatives during training.
- Cross-encoder reranking introduces additional computational latency.
- Fine-tuning on scientific documents may not generalize equally well to every research domain.
- Free GPU resources and search API usage are subject to availability and quotas.

---

## Future Improvements

- Parallel research agent execution
- Persistent vector indexing and embedding caching
- Distributed model inference
- LoRA and QLoRA model adaptation
- Custom CUDA kernels for similarity search
- Advanced model quantization
- Multi-document and PDF ingestion
- Research report export
- Larger-scale retrieval and agent evaluation benchmarks

---

## References

- LangGraph — https://github.com/langchain-ai/langgraph
- FAISS — https://github.com/facebookresearch/faiss
- Sentence Transformers — https://www.sbert.net/
- PyTorch — https://pytorch.org/
- BEIR Benchmark — https://github.com/beir-cellar/beir
- SciFact — https://github.com/allenai/scifact
- Ollama — https://ollama.com/
- Hugging Face — https://huggingface.co/
- RAGAS — https://docs.ragas.io/
- NVIDIA CUDA — https://developer.nvidia.com/cuda-zone

---

## Author

**Ahmed Sabzwari**

M.S. Computer Engineering — San José State University

Interests: Artificial Intelligence, Machine Learning, Deep Learning, GPU Computing, ML Infrastructure, and Software Engineering.

GitHub: https://github.com/AhmedSabz

---

DeepResearch AI demonstrates the end-to-end development of an autonomous AI system, encompassing information retrieval, transformer training, GPU computing, agent orchestration, quantitative evaluation, and production software engineering.
