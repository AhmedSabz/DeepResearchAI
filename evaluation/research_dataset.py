RESEARCH_DATASET = [
    {
        "id": "q1",
        "question": (
            "How does mixed-precision training improve "
            "transformer performance on NVIDIA GPUs, "
            "and what are its numerical stability limitations?"
        ),
        "expected_topics": [
            "FP16 and FP32 computation",
            "Tensor Core acceleration",
            "Memory efficiency",
            "Gradient underflow and overflow",
            "Loss scaling"
        ]
    },
    {
        "id": "q2",
        "question": (
            "Compare dense retrieval and BM25 sparse "
            "retrieval for retrieval-augmented generation."
        ),
        "expected_topics": [
            "Semantic embeddings",
            "Keyword matching",
            "Computational trade-offs",
            "Retrieval limitations",
            "Hybrid retrieval"
        ]
    },
    {
        "id": "q3",
        "question": (
            "Explain how retrieval-augmented generation "
            "reduces hallucinations in large language models."
        ),
        "expected_topics": [
            "External knowledge retrieval",
            "Evidence grounding",
            "Document relevance",
            "Hallucination limitations",
            "Citation support"
        ]
    },
    {
        "id": "q4",
        "question": (
            "Compare data parallelism, tensor parallelism, "
            "and pipeline parallelism in distributed "
            "deep learning."
        ),
        "expected_topics": [
            "Data parallelism",
            "Tensor parallelism",
            "Pipeline parallelism",
            "Communication overhead",
            "Memory requirements"
        ]
    },
    {
        "id": "q5",
        "question": (
            "How do model quantization and knowledge "
            "distillation reduce transformer inference costs?"
        ),
        "expected_topics": [
            "Reduced numerical precision",
            "Teacher-student learning",
            "Memory consumption",
            "Inference latency",
            "Accuracy trade-offs"
        ]
    }
]