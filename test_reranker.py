
from retrieval.reranker import Reranker

reranker = Reranker()

query = "How does CUDA accelerate deep learning?"

documents = [
    {
        "title": "Python",
        "content": "Python is a popular programming language."
    },
    {
        "title": "CUDA",
        "content": "CUDA accelerates deep learning through GPU parallel computation and tensor operations."
    },
    {
        "title": "Neural Networks",
        "content": "Neural networks learn patterns using gradient descent."
    },
    {
        "title": "GPU Training",
        "content": "NVIDIA GPUs accelerate neural network training by executing matrix multiplications in parallel."
    }
]

results = reranker.rerank(
    query,
    documents,
    top_k=3
)

for result in results:

    print("Title:", result["title"])

    print("Score:", result["rerank_score"])

    print()
