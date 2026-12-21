# DeepResearch AI

### Autonomous Multi-Agent Research System

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?logo=nvidia&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E)
![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-blue)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-orange)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)
![FP16](https://img.shields.io/badge/Inference-FP16-green)

## Overview

DeepResearch AI is an autonomous multi-agent research system that integrates large language models (LLMs), hybrid Retrieval-Augmented Generation (RAG), supervised transformer fine-tuning, and GPU-accelerated inference to generate evidence-grounded research reports with citations.

The system autonomously decomposes complex research questions, retrieves and ranks relevant information, analyzes evidence, verifies factual claims, identifies knowledge gaps, and iteratively refines its research through self-correcting agent workflows.

The project combines autonomous AI agents, information retrieval, deep learning, GPU computing, and quantitative machine learning evaluation.

A fine-tuned MiniLM cross-encoder achieves a **7.33% improvement in MRR@10** and a **5.93% improvement in NDCG@10** over its pretrained baseline on 300 held-out SciFact queries.

CUDA FP16 inference achieves a **4.09x speedup over GPU FP32**, reduces peak allocated GPU memory by **47.27%**, and processes approximately **2,077 query-document pairs per second** at batch size 32.

---

## Key Results

| Achievement | Result |
|---|---:|
| Scientific Document Corpus | 5,183 documents |
| Training Pairs | 4,175 |
| Hard-Negative Training Examples | 2,505 |
| Held-Out Test Queries | 300 |
| Test Recall@10 | **83.28%** |
| Test MRR@10 | **0.7001** |
| Test NDCG@10 | **0.7273** |
| Test MRR@10 Improvement over Pretrained | **+7.33%** |
| Test NDCG@10 Improvement over Pretrained | **+5.93%** |
| MRR@10 Improvement over BM25 | **+13.17%** |
| Training Loss Reduction | **39.71%** |
| CUDA FP16 vs. CUDA FP32 Speedup | **4.09x** |
| CUDA FP16 vs. CPU FP32 Speedup | **154.66x** |
| GPU Memory Reduction at Batch Size 32 | **47.27%** |
| Maximum Inference Throughput | **2,076.92 pairs/sec** |
| Maximum Observed FP16 Logit Difference | **0.0040** |

Retrieval quality metrics are measured on the held-out SciFact test dataset unless otherwise specified. GPU performance metrics are measured using controlled transformer forward-pass benchmarks.

---

## Features

- **Autonomous Multi-Agent Research:** Specialized agents for planning, information retrieval, evidence analysis, claim verification, reflection, and report generation.
- **Hybrid RAG:** Combines dense semantic retrieval and sparse keyword retrieval.
- **FAISS Vector Search:** Exact similarity search using normalized transformer embeddings.
- **BM25 Sparse Retrieval:** Statistical keyword-based document ranking.
- **Reciprocal Rank Fusion:** Combines dense and sparse retrieval rankings.
- **Cross-Encoder Reranking:** Transformer-based query-document relevance scoring.
- **Transformer Fine-Tuning:** Supervised adaptation of a pretrained MiniLM cross-encoder.
- **Hard-Negative Mining:** Generates challenging training examples using BM25 and FAISS.
- **CUDA Acceleration:** GPU-accelerated transformer training and inference.
- **Mixed-Precision Training:** FP16 computation with automatic gradient scaling.
- **FP16 Inference Optimization:** Reduced-precision transformer inference.
- **Batch Size Optimization:** Empirical evaluation of latency, throughput, and memory consumption.
- **GPU Memory Profiling:** Peak allocated GPU tensor memory measurement.
- **Autonomous Self-Correction:** Identifies knowledge gaps and generates follow-up research queries.
- **Claim Verification:** Evaluates generated claims against retrieved evidence.
- **Local LLM Inference:** Runs Qwen locally through Ollama.
- **Quantitative ML Evaluation:** Full-corpus retrieval benchmarking and controlled hardware performance experiments.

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
| Deep Learning | PyTorch |
| Numerical Computing | NumPy |
| Natural Language Processing | Hugging Face Transformers, Sentence Transformers |
| Large Language Models | Qwen 2.5, Ollama |
| Agent Orchestration | LangGraph |
| Dense Retrieval | FAISS |
| Sparse Retrieval | BM25 |
| Ranking Fusion | Reciprocal Rank Fusion |
| Reranking | MiniLM Cross-Encoder |
| GPU Computing | NVIDIA CUDA |
| Mixed-Precision Training | FP16, PyTorch AMP |
| Inference Optimization | FP16, Batch Processing |
| Optimization Algorithm | AdamW |
| Web Search | Tavily |
| Data Analysis | Pandas |
| Visualization | Matplotlib |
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

Processes retrieved documents through:

1. Document chunking
2. Transformer-based embedding generation
3. FAISS semantic similarity search
4. BM25 keyword retrieval
5. Reciprocal Rank Fusion
6. Cross-encoder reranking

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

BM25 ranks documents using:

- Term frequency
- Inverse document frequency
- Document length normalization

Sparse retrieval captures exact technical terminology and keyword relationships that may not be fully represented by dense embeddings.

### Reciprocal Rank Fusion

Reciprocal Rank Fusion combines dense and sparse retrieval rankings without requiring their relevance scores to share the same numerical scale.

$$
RRF(d) = \sum_{r \in R} \frac{1}{k + rank_r(d)}
$$

Where:

- `d` represents a document.
- `R` represents the retrieval systems.
- `rank_r(d)` represents the document's rank.
- `k = 60` is the smoothing constant.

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

The official test queries are excluded from training and hyperparameter selection.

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
    H --> I[Mixed-Precision Forward Propagation]
    I --> J[Binary Cross-Entropy Loss]
    J --> K[Backpropagation]
    K --> L[Gradient Scaling and Clipping]
    L --> M[AdamW Weight Updates]

    M --> N[Validation Evaluation]
    N --> O[Best Model Checkpoint]
    O --> P[Held-Out SciFact Evaluation]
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

### Implementation Highlights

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

No clear signs of overfitting were observed during the three training epochs.

### Training Loss Visualization

![Training and Validation Loss](evaluation/results/training_loss.png)

---

## Validation Evaluation

The pretrained and fine-tuned MiniLM cross-encoders were evaluated on 81 validation queries containing 420 labeled query-document pairs.

| Metric | Pretrained | Fine-Tuned | Relative Change |
|---|---:|---:|---:|
| Recall@5 | 0.9877 | 0.9877 | Maintained |
| MRR@5 | 0.7967 | **0.8584** | **+7.75%** |
| NDCG@5 | 0.8402 | **0.8868** | **+5.55%** |
| Average Reranking Latency | 29.13 ms | 16.93 ms | -41.87% |

Fine-tuning improved document relevance ranking while maintaining Recall@5.

These results measure sampled validation candidate ranking rather than full-corpus retrieval performance.

The observed latency difference is not attributed directly to fine-tuning because the underlying model architecture remains unchanged.

---

## Full-Corpus SciFact Benchmark

The retrieval evaluation compares five retrieval configurations across all 5,183 scientific documents using 300 held-out test queries.

The same hybrid retrieval configuration is used for both pretrained and fine-tuned cross-encoder reranking.

### Evaluation Configuration

| Parameter | Value |
|---|---|
| Dataset | BEIR SciFact |
| Corpus Size | 5,183 documents |
| Test Queries | 300 |
| Hybrid Candidate Pool | 50 documents |
| Final Retrieved Documents | 10 |
| Maximum Sequence Length | 256 tokens |
| RRF Smoothing Constant | 60 |

### Benchmark Results

| Retrieval System | Recall@5 | Recall@10 | Precision@10 | MRR@10 | NDCG@10 | Latency |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.7284 | 0.7740 | 0.0850 | 0.6186 | 0.6519 | 23.13 ms |
| FAISS | 0.7379 | 0.7833 | 0.0883 | 0.6047 | 0.6451 | 7.24 ms |
| Hybrid RRF | 0.7445 | 0.8242 | 0.0917 | 0.6497 | 0.6878 | 33.25 ms |
| Hybrid + Pretrained | 0.7518 | 0.8189 | 0.0920 | 0.6523 | 0.6866 | 164.88 ms |
| Hybrid + Fine-Tuned | **0.7788** | **0.8328** | **0.0937** | **0.7001** | **0.7273** | 168.67 ms |

### Retrieval Benchmark Visualization

![SciFact Retrieval Benchmark](evaluation/results/scifact_benchmark.png)

### Fine-Tuning Impact

| Metric | Pretrained Reranker | Fine-Tuned Reranker | Relative Improvement |
|---|---:|---:|---:|
| Recall@5 | 0.7518 | 0.7788 | +3.59% |
| Recall@10 | 0.8189 | 0.8328 | +1.70% |
| MRR@10 | 0.6523 | 0.7001 | **+7.33%** |
| NDCG@10 | 0.6866 | 0.7273 | **+5.93%** |

### Comparison Against BM25

| Metric | BM25 | Hybrid + Fine-Tuned | Relative Improvement |
|---|---:|---:|---:|
| Recall@5 | 0.7284 | 0.7788 | +6.92% |
| Recall@10 | 0.7740 | 0.8328 | +7.60% |
| MRR@10 | 0.6186 | 0.7001 | **+13.17%** |
| NDCG@10 | 0.6519 | 0.7273 | **+11.57%** |

### Key Findings

- The fine-tuned cross-encoder achieved the highest performance across all five retrieval quality metrics.
- Hybrid retrieval combines complementary lexical and semantic relevance signals.
- Domain-specific supervised fine-tuning improved ranking performance on unseen scientific queries.
- The fine-tuned reranking pipeline achieved better ranking quality with approximately 2.30% additional observed latency compared with the pretrained reranking pipeline.
- Cross-encoder reranking improves retrieval quality at the cost of additional computational latency.

---

## GPU Inference Optimization

The fine-tuned MiniLM cross-encoder was benchmarked across CPU FP32, CUDA FP32, and CUDA FP16 inference configurations.

The experiments evaluate the effects of hardware acceleration, numerical precision, and batch size on transformer inference performance.

```mermaid
flowchart TD
    A[Fine-Tuned MiniLM Checkpoint] --> B[Fixed Query-Document Inputs]
    B --> C[Tokenization]
    C --> D[CPU FP32]
    C --> E[CUDA FP32]
    C --> F[CUDA FP16]

    D --> G[Batch Size Evaluation]
    E --> G
    F --> G

    G --> H[Latency]
    G --> I[Throughput]
    G --> J[GPU Memory]
    G --> K[Numerical Differences]
```

### Benchmark Configuration

| Parameter | Value |
|---|---|
| Model | Fine-Tuned MiniLM Cross-Encoder |
| Inference Configurations | CPU FP32, CUDA FP32, CUDA FP16 |
| Batch Sizes | 1, 8, 16, 32, 64 |
| Sequence Length | 256 tokens |
| Warm-Up Iterations | 5 |
| Timed Iterations | 20 |
| Inference Mode | torch.inference_mode |
| Timing Method | High-resolution timer with CUDA synchronization |
| Memory Metric | Peak Allocated GPU Tensor Memory |

### Inference Throughput

Throughput is measured in query-document pairs per second.

| Batch Size | CPU FP32 | CUDA FP32 | CUDA FP16 |
|---:|---:|---:|---:|
| 1 | 14.43 | 173.67 | 253.63 |
| 8 | 14.14 | 484.53 | 1,887.78 |
| 16 | 14.50 | 499.03 | 1,977.20 |
| 32 | 13.43 | 507.28 | **2,076.92** |
| 64 | 12.78 | 499.79 | 1,945.27 |

![Inference Throughput](evaluation/results/inference_throughput.png)

### Mean Batch Inference Latency

| Batch Size | CPU FP32 | CUDA FP32 | CUDA FP16 |
|---:|---:|---:|---:|
| 1 | 69.31 ms | 5.76 ms | 3.94 ms |
| 8 | 565.85 ms | 16.51 ms | 4.24 ms |
| 16 | 1,103.42 ms | 32.06 ms | 8.09 ms |
| 32 | 2,382.89 ms | 63.08 ms | **15.41 ms** |
| 64 | 5,006.86 ms | 128.05 ms | 32.90 ms |

![Inference Latency](evaluation/results/inference_latency.png)

### GPU Memory Consumption

Peak allocated GPU memory is measured in MiB.

| Batch Size | CUDA FP32 | CUDA FP16 | Memory Reduction |
|---:|---:|---:|---:|
| 1 | 99.41 | 54.68 | 44.99% |
| 8 | 127.83 | 70.04 | 45.21% |
| 16 | 160.87 | 86.58 | 46.18% |
| 32 | 226.97 | 119.68 | **47.27%** |
| 64 | 363.15 | 188.99 | **47.96%** |

![GPU Memory Consumption](evaluation/results/gpu_memory.png)

### Hardware and Precision Speedup

| Batch Size | CUDA FP32 vs. CPU FP32 | CUDA FP16 vs. CPU FP32 | CUDA FP16 vs. CUDA FP32 |
|---:|---:|---:|---:|
| 1 | 12.04x | 17.58x | 1.46x |
| 8 | 34.27x | 133.52x | 3.90x |
| 16 | 34.41x | 136.35x | 3.96x |
| 32 | 37.78x | **154.66x** | **4.09x** |
| 64 | 39.10x | 152.18x | 3.89x |

### Optimal Measured Inference Configuration

Among the evaluated configurations, CUDA FP16 with batch size 32 achieved the highest measured throughput.

| Parameter | Result |
|---|---:|
| Precision | FP16 |
| Device | CUDA |
| Batch Size | 32 |
| Sequence Length | 256 tokens |
| Throughput | **2,076.92 pairs/sec** |
| Mean Batch Latency | **15.41 ms** |
| P95 Batch Latency | **16.45 ms** |
| Peak Allocated GPU Memory | **119.68 MiB** |
| Speedup over CPU FP32 | **154.66x** |
| Speedup over CUDA FP32 | **4.09x** |
| Memory Reduction over CUDA FP32 | **47.27%** |
| Latency Reduction over CUDA FP32 | **75.58%** |

### Numerical Precision Analysis

Reduced-precision inference was compared against CPU FP32 logits to measure numerical differences.

| Batch Size | Maximum Absolute Logit Difference | Mean Absolute Logit Difference |
|---:|---:|---:|
| 1 | 0.0037 | 0.0037 |
| 8 | 0.0037 | 0.0018 |
| 16 | 0.0027 | 0.0013 |
| 32 | 0.0030 | 0.0013 |
| 64 | 0.0040 | 0.0014 |

The maximum observed absolute logit difference was 0.0040 across the benchmarked inputs.

These results demonstrate small numerical deviations under FP16 inference. However, numerical similarity alone does not guarantee identical document rankings.

### GPU Benchmark Methodology

The performance profiling implementation uses:

- Identical input batches across hardware and precision configurations
- Fixed sequence length of 256 tokens
- Model evaluation mode
- Disabled gradient computation
- Warm-up iterations before timing
- CUDA synchronization for accurate timing
- High-resolution execution timers
- Average and P95 latency measurements
- Throughput calculation
- Peak allocated GPU memory profiling
- Numerical comparison against CPU FP32 outputs

The benchmark isolates transformer forward-pass execution. Tokenization, CPU-to-GPU input transfer, document retrieval, model loading, and LLM generation are excluded from the timed region.

Consequently, the reported speedups represent model inference improvements rather than end-to-end research application speedups.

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

## Evaluation Metrics

| Metric | Description |
|---|---|
| Recall@K | Fraction of relevant documents retrieved within the top K results |
| Precision@K | Fraction of the top K results that are relevant |
| MRR@K | Mean reciprocal rank of the first relevant document within the top K results |
| NDCG@K | Ranking quality with greater importance assigned to highly ranked relevant documents |
| Mean Latency | Average execution time |
| P95 Latency | 95th percentile execution time |
| Throughput | Number of query-document pairs processed per second |
| GPU Memory | Peak allocated GPU tensor memory |
| Speedup | Baseline latency divided by optimized latency |
| Numerical Difference | Absolute difference between reference and reduced-precision logits |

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
|   +-- scifact_benchmark.py
|   +-- gpu_benchmark.py
|   +-- results/
|       +-- pretrained_baseline.json
|       +-- finetuned_validation.json
|       +-- training_history.json
|       +-- training_loss.png
|       +-- scifact_benchmark.json
|       +-- scifact_benchmark.png
|       +-- gpu_benchmark.json
|       +-- gpu_benchmark_metadata.json
|       +-- gpu_speedup.csv
|       +-- inference_throughput.png
|       +-- inference_latency.png
|       +-- gpu_memory.png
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
- NVIDIA GPU and CUDA-compatible PyTorch installation for GPU training and benchmarking

GPU hardware is optional for CPU-based research inference.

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

For GPU training, ensure the installed PyTorch build supports the available CUDA environment.

### Configure Ollama

Download Ollama from:

https://ollama.com/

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

### Example Research Question

```text
Compare FP32, FP16, and BF16 precision in transformer
training with respect to memory consumption, numerical
stability, and computational performance.
```

The system autonomously executes research planning, web search, hybrid retrieval, evidence analysis, claim verification, reflection, and report generation.

The final report contains supported findings, source citations, and acknowledged knowledge gaps.

---

## Reproducing the Machine Learning Experiments

### 1. Download the Dataset

```bash
python -m training.download_dataset
```

### 2. Verify the Dataset

```bash
python -m training.dataset
```

### 3. Generate Training and Validation Pairs

```bash
python -m training.prepare_pairs
```

### 4. Verify CUDA Availability

```python
import torch

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)
```

### 5. Evaluate the Pretrained Model

```bash
python -m training.baseline
```

### 6. Fine-Tune the Cross-Encoder

```bash
python -m training.train
```

The best model checkpoint is saved to:

```text
models/finetuned-reranker/
```

### 7. Run Preliminary Retrieval Evaluation

```bash
python -m evaluation.benchmark
```

### 8. Run Full-Corpus SciFact Evaluation

```bash
python -m evaluation.scifact_benchmark
```

### 9. Run GPU Performance Benchmark

```bash
python -m evaluation.gpu_benchmark
```

Experiment results are saved to:

```text
evaluation/results/
```

---

## Engineering Design Decisions

### Hybrid Retrieval Instead of Dense Retrieval Alone

Dense retrieval captures semantic relationships, while BM25 captures exact terminology.

Combining both approaches provides complementary retrieval signals and improves candidate retrieval diversity.

### Two-Stage Retrieval Architecture

Bi-encoders efficiently retrieve candidate documents, while cross-encoders perform more computationally expensive relevance scoring on a smaller candidate set.

This architecture balances retrieval quality with computational efficiency.

### Hard-Negative Mining

Hard negatives provide more challenging training examples than random sampling alone, encouraging the model to learn more precise relevance representations.

### Transfer Learning

Fine-tuning a pretrained MiniLM model reduces computational requirements and leverages previously learned language representations.

### CUDA-Accelerated Training

GPU acceleration enables parallel tensor computation for transformer forward propagation, backpropagation, and parameter optimization.

### Mixed-Precision Training

Automatic mixed-precision computation reduces memory and computational requirements for eligible operations while maintaining numerical stability through gradient scaling.

### Reduced-Precision Inference

FP16 inference reduces floating-point storage requirements and accelerates eligible GPU operations.

Controlled benchmarks quantify the resulting latency, throughput, and memory improvements.

### Empirical Batch Size Selection

Batch sizes are evaluated experimentally rather than selected arbitrarily.

Batch size 32 achieved the highest measured CUDA FP16 inference throughput among the tested configurations.

### Local LLM Inference

Locally hosted open-weight models eliminate per-token LLM API charges and provide control over model selection and inference configuration.

### Bounded Autonomous Execution

Research iteration limits, query deduplication, and conditional graph routing prevent indefinite agent execution.

### Modular Architecture

Independent agent, retrieval, training, evaluation, and performance profiling modules improve maintainability, extensibility, and reproducibility.

### Reproducible Machine Learning

Fixed random seeds, query-level dataset splitting, documented training configurations, validation-based checkpoint selection, and structured experiment logging support reproducible experimentation.

---

## Limitations

- Local LLM response quality depends on the selected model and available hardware.
- LLM-based claim verification does not guarantee factual correctness.
- Web search quality depends on external search services.
- Unjudged documents may introduce false-negative training labels.
- Cross-encoder reranking introduces additional computational latency.
- Scientific-domain fine-tuning may not generalize equally well to other research domains.
- GPU performance measurements depend on hardware, batch size, sequence length, and runtime conditions.
- Forward-pass inference benchmarks do not represent end-to-end application latency.
- Small FP16 logit differences do not independently establish equivalent retrieval ranking quality.
- FAISS similarity search uses a CPU-based index; CUDA acceleration is applied to transformer computations.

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

---

DeepResearch AI demonstrates the end-to-end engineering of autonomous AI research workflows, hybrid information retrieval, supervised transformer fine-tuning, GPU inference optimization, and quantitative machine learning evaluation.
