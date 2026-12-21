
DOCUMENTS = [
    {
        "id": 0,
        "content": "CUDA enables GPU parallel computing for deep learning."
    },
    {
        "id": 1,
        "content": "Backpropagation computes gradients for neural network training."
    },
    {
        "id": 2,
        "content": "Transformers use self-attention to model relationships between tokens."
    },
    {
        "id": 3,
        "content": "FAISS enables efficient similarity search over dense vectors."
    },
    {
        "id": 4,
        "content": "BM25 ranks documents using term frequency and inverse document frequency."
    },
    {
        "id": 5,
        "content": "PyTorch uses automatic differentiation to compute gradients."
    },
    {
        "id": 6,
        "content": "GPU tensor cores accelerate matrix multiplication in deep learning."
    },
    {
        "id": 7,
        "content": "RAG retrieves external documents to ground language model responses."
    },
    {
        "id": 8,
        "content": "Cross-encoders jointly process queries and documents to predict relevance."
    },
    {
        "id": 9,
        "content": "Italian pasta is commonly served with tomato sauce."
    },
    {
        "id": 10,
        "content": "Quantization reduces model memory requirements by lowering numerical precision."
    },
    {
        "id": 11,
        "content": "Sentence embeddings represent semantic information as numerical vectors."
    }
]


QUERIES = [
    {
        "query": "How do GPUs accelerate deep learning?",
        "relevant": [0, 6]
    },
    {
        "query": "How are gradients computed in neural networks?",
        "relevant": [1, 5]
    },
    {
        "query": "How does semantic vector search work?",
        "relevant": [3, 11]
    },
    {
        "query": "How does keyword-based document ranking work?",
        "relevant": [4]
    },
    {
        "query": "How do transformers process relationships between tokens?",
        "relevant": [2]
    },
    {
        "query": "How can language models use external evidence?",
        "relevant": [7]
    },
    {
        "query": "How can language model memory consumption be reduced?",
        "relevant": [10]
    },
    {
        "query": "How can query-document relevance be predicted?",
        "relevant": [8]
    }
]
