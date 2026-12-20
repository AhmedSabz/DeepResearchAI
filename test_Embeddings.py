
from retrieval.embeddings import EmbeddingModel

model = EmbeddingModel()

sentences = [
    "How do neural networks learn?",
    "How are deep learning models trained?",
    "How do I cook pasta?"
]

embeddings = model.encode(sentences)

print("Embedding shape:", embeddings.shape)

print("First 10 dimensions:")
print(embeddings[0][:10])

similarity = embeddings @ embeddings.T

print("\nCosine similarity matrix:")
print(similarity)
