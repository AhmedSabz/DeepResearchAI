# DeepResearch AI
### Autonomous Multi-Agent Research System

DeepResearch AI is an autonomous AI research system that integrates large language models, multi-agent orchestration, hybrid Retrieval-Augmented Generation (RAG), and CUDA-accelerated transformer fine-tuning to generate evidence-grounded research reports with citations.

The system autonomously decomposes complex research questions, retrieves and ranks relevant documents, verifies factual claims, identifies knowledge gaps, and iteratively refines its research through conditional agent workflows.

A custom fine-tuned MiniLM cross-encoder improves document ranking performance by **7.75% MRR@5** and **5.55% NDCG@5** over its pretrained baseline on sampled SciFact validation candidates.

## Key Achievements

| Achievement | Result |
|---|---:|
| Scientific document corpus | 5,183 |
| Training pairs | 4,175 |
| Validation pairs | 420 |
| Hard-negative training examples | 2,505 |
| Validation MRR@5 improvement | +7.75% |
| Validation NDCG@5 improvement | +5.55% |
| Validation Recall@5 | 98.77% |
| Training loss reduction | 39.71% |
| Validation loss reduction | 8.94% |
| Total epoch execution time | 52.19 seconds |
| Project development cost to date | $0 |
