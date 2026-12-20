
from retrieval.embeddings import EmbeddingModel
from retrieval.vector_store import VectorStore

embedding_model = EmbeddingModel()

store = VectorStore(embedding_model)

documents = [
    {
        "title": "Neural Networks",
        "content": "Neural networks learn through backpropagation and gradient descent."
    },
    {
        "title": "Deep Learning",
        "content": "Deep learning uses multilayer neural networks to learn complex patterns."
    },
    {
        "title": "Cooking",
        "content": "Pasta is commonly prepared with tomato sauce."
    },
    {
        "title": "CUDA",
        "content": "CUDA enables parallel computation on NVIDIA GPUs."
    }
]

store.add_documents(documents)

results = store.search(
    "How do neural networks learn?",
    top_k=2
)

for result in results:

    print("Title:", result["title"])

    print("Content:", result["content"])

    print("Similarity:", result["similarity_score"])

    print()
