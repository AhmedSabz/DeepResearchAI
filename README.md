# DeepResearch AI

### Autonomous Multi-Agent Research System

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?logo=nvidia&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E)
![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-blue)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-orange)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)

## Overview

DeepResearch AI is an autonomous multi-agent research system that combines large language models (LLMs), hybrid Retrieval-Augmented Generation (RAG), and CUDA-accelerated transformer fine-tuning to generate evidence-grounded research reports with citations.

The system autonomously decomposes complex research questions, retrieves relevant information, analyzes evidence, verifies claims, and iteratively conducts additional research through self-correcting agent workflows.

A fine-tuned MiniLM cross-encoder improves document ranking performance by **7.75% MRR@5** and **5.55% NDCG@5** over its pretrained baseline on sampled SciFact validation candidates.

The system utilizes locally hosted open-weight language models and open-source machine learning frameworks, eliminating the need for paid LLM APIs.

---

## Key Results

| Metric | Result |
|---|---:|
| Scientific Document Corpus | 5,183 documents |
| Training Pairs | 4,175 |
| Validation Pairs | 420 |
| Hard-Negative Training Examples | 2,505 |
| Validation MRR@5 Improvement | **+7.75%** |
| Validation NDCG@5 Improvement | **+5.55%** |
| Validation Recall@5 | **98.77%** |
| Training Loss Reduction | **39.71%** |
| Validation Loss Reduction | **8.94%** |
| Total Epoch Execution Time | 52.19 seconds |

---

## Features

- **Autonomous Multi-Agent Research:** Specialized agents for research planning, information retrieval, evidence analysis, claim verification, reflection, and report generation.
- **Hybrid RAG:** Combines semantic and keyword-based retrieval to identify relevant evidence.
- **FAISS Vector Search:** Efficient similarity search using normalized transformer embeddings.
- **BM25 Sparse Retrieval:** Statistical keyword-based document ranking.
- **Reciprocal Rank Fusion:** Combines dense and sparse retrieval rankings.
- **Cross-Encoder Reranking:** Transformer-based query-document relevance scoring.
- **Transformer Fine-Tuning:** Supervised adaptation of a pretrained MiniLM cross-encoder.
- **Hard-Negative Mining:** Generates challenging training examples using BM25 and FAISS.
- **CUDA Acceleration:** GPU-accelerated transformer training and inference.
- **Mixed-Precision Training:** FP16 computation with automatic gradient scaling.
- **Autonomous Self-Correction:** Identifies knowledge gaps and generates follow-up research queries.
- **Claim Verification:** Evaluates generated claims against retrieved evidence.
- **Local LLM Inference:** Runs Qwen locally through Ollama.
- **Quantitative ML Evaluation:** Measures retrieval quality using Recall@K, Precision@K, MRR@K, NDCG@K, and latency.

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

    H --> I[Cross-Encoder Reranking]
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
| Natural Language Processing | Hugging Face Transformers, Sentence Transformers |
| Large Language Models | Qwen 2.5, Ollama |
| Agent Orchestration | LangGraph |
| Dense Retrieval | FAISS |
| Sparse Retrieval | BM25 |
| Ranking Fusion | Reciprocal Rank Fusion |
| Reranking | MiniLM Cross-Encoder |
| GPU Computing | NVIDIA CUDA |
| Mixed Precision | FP16, PyTorch AMP |
| Optimization | AdamW, Learning Rate Scheduling |
| Web Search | Tavily |
| Evaluation | Custom Information Retrieval Metrics |
| Dataset | BEIR SciFact |
| Training Environment | Google Colab, NVIDIA GPU |
| Version Control | Git, GitHub |

---

## Multi-Agent Research Workflow

### Planning Agent

Analyzes complex research questions and decomposes them into focused search queries using structured LLM outputs.

### Research Agent

Executes web searches, collects relevant documents, eliminates duplicate sources, and accumulates evidence across research iterations.

### Retrieval Pipeline

Processes retrieved documents through document chunking, transformer embeddings, FAISS similarity search, BM25 keyword retrieval, Reciprocal Rank Fusion, and cross-encoder reranking.

### Evidence Analysis Agent

Extracts factual claims from retrieved documents and identifies unresolved knowledge gaps relevant to the original research question.

### Claim Verification Agent

Evaluates extracted claims against retrieved evidence, identifies unsupported claims, and associates supported findings with source citations.

### Reflection Agent

Generates targeted follow-up research queries when existing evidence is insufficient.

### Report Generation Agent

Synthesizes supported claims into an evidence-grounded research report containing citations, conclusions, and acknowledged knowledge gaps.

---

## Hybrid Retrieval-Augmented Generation

DeepResearch AI implements a two-stage retrieval architecture that balances retrieval quality with computational efficiency.

```mermaid
flowchart LR
    A[Research Query] --> B[Dense Retrieval]
    A --> C[Sparse Retrieval]

    D[Document Corpus] --> B
    D --> C

    B --> E[Reciprocal Rank Fusion]
    C --> E

    E --> F[Candidate Documents]
    F --> G[Cross-Encoder Reranking]
    G --> H[Top Evidence Passages]
```

### Document Chunking

Retrieved documents are divided into overlapping passages to preserve contextual information while reducing downstream processing requirements.

| Parameter | Value |
|---|---:|
| Chunk Size | 150 words |
| Chunk Overlap | 30 words |

### Dense Retrieval

The `all-MiniLM-L6-v2` sentence transformer generates 384-dimensional normalized document embeddings.

FAISS performs exact inner-product similarity search using `IndexFlatIP`.

For normalized embeddings, inner-product similarity is equivalent to cosine similarity.

### Sparse Retrieval

BM25 ranks documents using term frequency, inverse document frequency, and document length normalization.

Sparse retrieval captures exact technical terminology and keyword relationships that may not be fully represented by dense embeddings.

### Reciprocal Rank Fusion

Reciprocal Rank Fusion combines dense and sparse retrieval rankings without requiring their relevance scores to share the same numerical scale.

$$
RRF(d) = \sum_{r \in R} \frac{1}{k + rank_r(d)}
$$

The smoothing constant is configured as `k = 60`.

### Cross-Encoder Reranking

A MiniLM cross-encoder jointly processes query-document pairs and predicts relevance scores.

Unlike bi-encoders, cross-encoders enable direct attention between query and document tokens, providing more detailed relevance scoring.

Expensive cross-encoder computation is restricted to a smaller set of retrieved candidate documents.

---

## Machine Learning Training Pipeline

DeepResearch AI implements supervised transformer fine-tuning using PyTorch, Hugging Face Transformers, CUDA acceleration, hard-negative mining, and mixed-precision computation.

The objective is to improve the pretrained cross-encoder's ability to distinguish relevant scientific evidence from superficially similar documents.

### Dataset: BEIR SciFact

SciFact is a scientific claim verification and evidence retrieval dataset containing scientific documents and annotated relevance judgments.

| Dataset Component | Count |
|---|---:|
| Scientific Documents | 5,183 |
| Total Queries | 1,109 |
| Original Training Queries | 809 |
| Training Queries | 728 |
| Validation Queries | 81 |
| Held-Out Test Queries | 300 |
| Training Pairs | 4,175 |
| Validation Pairs | 420 |

The original training split is divided into approximately 90% training and 10% validation queries using a fixed random seed.

Training, validation, and test query IDs are disjoint to prevent query-level data leakage.

The official test queries are excluded from training and validation.

### Hard-Negative Mining

BM25 and FAISS retrieve challenging negative documents that share lexical or semantic similarities with the original query.

| Example Type | Training | Validation |
|---|---:|---:|
| Positive Examples | 835 | 84 |
| Hard Negatives | 2,505 | 252 |
| Random Negatives | 835 | 84 |
| Total | 4,175 | 420 |

The training dataset consists of:

- 20% positive examples
- 60% hard-negative examples
- 20% random-negative examples

This 1:3:1 sampling ratio encourages the model to learn more discriminative relevance representations.

Documents without positive relevance judgments are treated as presumed negatives, which introduces the possibility of false-negative labels.

### Training Architecture

```mermaid
flowchart TD
    A[SciFact Dataset] --> B[Reproducible Dataset Splitting]
    B --> C[BM25 and FAISS Hard-Negative Mining]
    C --> D[4,175 Labeled Training Pairs]

    D --> E[PyTorch Dataset and DataLoader]
    E --> F[Transformer Tokenization]
    F --> G[CUDA Tensor Transfer]

    G --> H[Pretrained MiniLM Cross-Encoder]
    H --> I[FP16 Forward Propagation]
    I --> J[Binary Cross-Entropy Loss]
    J --> K[Backpropagation]
    K --> L[Gradient Scaling and Clipping]
    L --> M[AdamW Weight Updates]

    M --> N[Validation Evaluation]
    N --> O[Best Model Checkpoint]
```

---

## Model Configuration

| Parameter | Configuration |
|---|---|
| Base Model | cross-encoder/ms-marco-MiniLM-L6-v2 |
| Architecture | Transformer Cross-Encoder |
| Training Method | Supervised Fine-Tuning |
| Framework | PyTorch, Hugging Face Transformers |
| Hardware | NVIDIA CUDA GPU |
| Precision | FP16 Mixed Precision |
| Optimizer | AdamW |
| Loss Function | BCEWithLogitsLoss |
| Epochs | 3 |
| Batch Size | 16 |
| Initial Learning Rate | 2e-5 |
| Maximum Sequence Length | 256 tokens |
| Weight Decay | 0.01 |
| Learning Rate Scheduler | Linear Decay with Warmup |
| Warmup Ratio | 10% |
| Gradient Clipping | 1.0 |
| Random Seed | 42 |
| Scheduled Optimization Steps | 783 |

---

## CUDA-Accelerated Deep Learning

The training pipeline utilizes PyTorch's CUDA backend for GPU-accelerated tensor computation and transformer optimization.

### Implementation

- Custom PyTorch Dataset and DataLoader
- Dynamic padding and transformer tokenization
- CPU-to-GPU tensor transfers
- CUDA-accelerated forward propagation
- Binary cross-entropy loss calculation
- Backpropagation and gradient computation
- FP16 automatic mixed-precision training
- Dynamic gradient scaling
- Gradient clipping
- AdamW parameter optimization
- Learning rate scheduling
- Validation-based model checkpointing
- Structured JSON experiment logging

### Mixed-Precision Training

Automatic mixed-precision training uses FP16 for eligible computational operations while maintaining higher precision where necessary for numerical stability.

PyTorch's automatic gradient scaler mitigates gradient underflow during backpropagation.

### Loss Function

The cross-encoder is optimized using binary cross-entropy with logits.

$$
L = -[y\log(p) + (1-y)\log(1-p)]
$$

Where:

- `y` represents the ground-truth relevance label.
- `p` represents the predicted relevance probability.
- `L` represents the classification loss.

The objective is to assign higher relevance scores to positive query-document pairs and lower relevance scores to negative pairs.

---

## Training Results

### Training and Validation Loss

| Epoch | Training Loss | Validation Loss | Duration |
|---|---:|---:|---:|
| 1 | 0.497837 | 0.357013 | 18.42 s |
| 2 | 0.346554 | 0.327818 | 16.88 s |
| 3 | 0.300121 | 0.325081 | 16.89 s |

### Training Summary

| Metric | Result |
|---|---:|
| Initial Training Loss | 0.497837 |
| Final Training Loss | 0.300121 |
| Training Loss Reduction | **39.71%** |
| Initial Validation Loss | 0.357013 |
| Final Validation Loss | 0.325081 |
| Validation Loss Reduction | **8.94%** |
| Total Epoch Execution Time | 52.19 seconds |
| Training Sample Exposures | 12,525 |
| Best Checkpoint | Epoch 3 |

Both training and validation losses consistently decreased across all three epochs.

Epoch 3 achieved the lowest validation loss and was selected as the best model checkpoint.

No clear signs of overfitting were observed during the three training epochs, although validation results alone do not establish generalization.

---

## Model Evaluation

### Pretrained vs. Fine-Tuned Cross-Encoder

The pretrained and fine-tuned MiniLM cross-encoders were evaluated on 81 validation queries containing 420 labeled query-document pairs.

| Metric | Pretrained | Fine-Tuned | Relative Change |
|---|---:|---:|---:|
| Recall@5 | 0.9877 | 0.9877 | Maintained |
| MRR@5 | 0.7967 | **0.8584** | **+7.75%** |
| NDCG@5 | 0.8402 | **0.8868** | **+5.55%** |
| Average Reranking Latency | 29.13 ms | 16.93 ms | -41.87% |

### Key Findings

- Fine-tuning improved MRR@5 by 7.75%, demonstrating improved placement of the first relevant document.
- NDCG@5 improved by 5.55%, demonstrating improved overall ranking quality.
- Recall@5 remained at 98.77% on sampled validation candidates.
- Training loss decreased by 39.71%.
- Validation loss decreased by 8.94%.
- Pretrained inference recorded approximately 181.27 MB of peak allocated GPU memory.

The observed latency difference is not attributed directly to fine-tuning because the underlying model architecture remains unchanged.

These results measure sampled validation candidate ranking rather than full-corpus retrieval performance.

### Preliminary Retrieval Benchmark

The initial retrieval benchmark compared four retrieval configurations using 12 documents and 8 manually labeled queries.

| Retrieval System | Recall@5 | Precision@5 | MRR@5 | NDCG@5 | Latency |
|---|---:|---:|---:|---:|---:|
| BM25 | 1.0000 | 0.2750 | 0.8750 | 0.8977 | 0.33 ms |
| FAISS | 1.0000 | 0.2750 | 1.0000 | 1.0000 | 24.05 ms |
| Hybrid RRF | 1.0000 | 0.2750 | 1.0000 | 1.0000 | 17.83 ms |
| Hybrid + Reranker | 1.0000 | 0.2750 | 1.0000 | 1.0000 | 126.30 ms |

These preliminary results validate the retrieval implementation. The small dataset and observed ceiling effects limit their generalizability.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Recall@K | Fraction of relevant documents retrieved within the top K results |
| Precision@K | Fraction of the top K results that are relevant |
| MRR@K | Mean reciprocal rank of the first relevant document within the top K results |
| NDCG@K | Ranking quality with greater importance assigned to highly ranked relevant documents |
| Inference Latency | Average execution time per query or reranking operation |
| GPU Memory | GPU memory allocated during computation |

---

## Autonomous Self-Correction

DeepResearch AI implements conditional graph routing through LangGraph.

The analysis and verification agents determine whether additional research is necessary based on:

- Supported claims
- Unsupported claims
- Knowledge gaps
- Previously executed research queries
- Remaining research budget

The reflection agent generates targeted follow-up queries when retrieved evidence is insufficient.

### Research Constraints

| Parameter | Default |
|---|---:|
| Initial Search Queries | 3 |
| Follow-Up Queries | 2 |
| Maximum Research Rounds | 3 |
| Maximum Search Calls | 7 |
| Verification Threshold | 80% |
| Retrieved Evidence Passages | 5 |

These constraints prevent unbounded agent execution and limit computational and API resource consumption.

The verification score represents model-judged evidence support rather than independently established factual accuracy.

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
|   +-- __init__.py
|   +-- download_dataset.py
|   +-- dataset.py
|   +-- prepare_pairs.py
|   +-- baseline.py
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
+-- data/
+-- models/
+-- .gitignore
+-- requirements.txt
+-- main.py
+-- README.md
```

Datasets, trained model weights, virtual environments, and API credentials are excluded from version control.

---

## Installation

### Prerequisites

- Python 3.12
- Git
- Ollama
- Tavily API key
- NVIDIA GPU and CUDA-compatible PyTorch installation for GPU training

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

For GPU training, ensure that the installed PyTorch build supports the available CUDA environment.

### Configure Ollama

Download Ollama from https://ollama.com/.

Pull the Qwen model:

```bash
ollama pull qwen2.5:3b
```

Verify model availability:

```bash
ollama list
```

### Configure Environment Variables

Create a `.env` file in the repository root:

```env
TAVILY_API_KEY=your_api_key
```

Never commit API credentials to version control.

---

## Running the Research Agent

```bash
python main.py
```

Example research question:

```text
Compare FP32, FP16, and BF16 precision in transformer
training with respect to memory consumption, numerical
stability, and computational performance.
```

The system autonomously executes research planning, web search, hybrid retrieval, evidence analysis, claim verification, reflection, and report generation.

The final report contains supported findings, source citations, and acknowledged knowledge gaps.

---

## Reproducing the Training Pipeline

### Download the Dataset

```bash
python -m training.download_dataset
```

### Verify the Dataset

```bash
python -m training.dataset
```

### Generate Training and Validation Pairs

```bash
python -m training.prepare_pairs
```

### Verify CUDA Availability

```python
import torch

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)
```

### Evaluate the Pretrained Model

```bash
python -m training.baseline
```

### Fine-Tune the Cross-Encoder

```bash
python -m training.train
```

The best-performing model checkpoint is saved to:

```text
models/finetuned-reranker/
```

Experiment results are saved to:

```text
evaluation/results/pretrained_baseline.json
evaluation/results/training_history.json
evaluation/results/finetuned_validation.json
```

### Run Retrieval Benchmark

```bash
python -m evaluation.benchmark
```

---

## Engineering Design Decisions

### Hybrid Retrieval

Dense retrieval captures semantic relationships, while BM25 captures exact terminology. Combining both approaches provides complementary retrieval signals.

### Two-Stage Ranking

Bi-encoders efficiently retrieve candidate documents, while cross-encoders perform more computationally expensive relevance scoring on a smaller candidate set.

### Hard-Negative Mining

Hard negatives provide more challenging training examples than random sampling alone, encouraging the model to learn more precise relevance representations.

### Transfer Learning

Fine-tuning a pretrained MiniLM model reduces computational requirements and leverages previously learned language representations.

### CUDA and Mixed Precision

GPU acceleration enables parallel tensor computation, while mixed-precision training reduces computational and memory requirements for eligible operations.

### Local LLM Inference

Locally hosted open-weight models eliminate per-token LLM API charges and provide control over model selection and inference configuration.

### Bounded Autonomous Execution

Research iteration limits, query deduplication, and conditional graph routing prevent indefinite agent execution.

### Reproducible Machine Learning

Fixed random seeds, query-level dataset splitting, documented training configurations, validation-based checkpoint selection, and structured result logging support reproducible experimentation.

---

## Limitations

- Local LLM response quality depends on the selected model and available hardware.
- LLM-based claim verification does not guarantee factual correctness.
- Web search quality depends on external search services.
- Unjudged documents may introduce false-negative training labels.
- Cross-encoder reranking introduces additional computational latency.
- Scientific-domain fine-tuning may not generalize equally well to other research domains.
- Sampled validation rankings do not represent full-corpus retrieval performance.

---

## References

- [PyTorch](https://pytorch.org/)
- [NVIDIA CUDA](https://developer.nvidia.com/cuda-zone)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Sentence Transformers](https://www.sbert.net/)
- [MiniLM Cross-Encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)
- [LangGraph](https://github.com/langchain-ai/langgraph)
- [FAISS](https://github.com/facebookresearch/faiss)
- [BEIR Benchmark](https://github.com/beir-cellar/beir)
- [SciFact Dataset](https://github.com/allenai/scifact)
- [Ollama](https://ollama.com/)
- [Qwen](https://github.com/QwenLM/Qwen)
- [Tavily](https://tavily.com/)

---

## Author

**Ahmed Sabzwari**

M.S. Computer Engineering | San Jose State University

Artificial Intelligence | Machine Learning | Deep Learning | GPU Computing | ML Infrastructure | Software Engineering

[GitHub](https://github.com/AhmedSabz)
