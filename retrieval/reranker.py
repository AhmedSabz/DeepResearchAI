
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from core.config import (
    DEVICE,
    PRECISION,
    MODEL_PATH,
    BATCH_SIZE,
    MAX_LENGTH
)


class Reranker:

    def __init__(
        self,
        model_name=None,
        device=None,
        max_length=MAX_LENGTH,
        precision=None,
        batch_size=None
    ):

        self.model_name = model_name or MODEL_PATH

        self.device = torch.device(
            device or DEVICE
        )

        self.precision = precision or PRECISION

        if self.device.type == "cpu":
            self.precision = "fp32"

        if self.precision not in {"fp16", "fp32"}:
            raise ValueError("Unsupported precision.")

        self.dtype = (
            torch.float16
            if self.precision == "fp16"
            else torch.float32
        )

        self.batch_size = (
            batch_size
            if batch_size is not None
            else BATCH_SIZE
        )

        if self.batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        self.max_length = max_length

        print("Loading reranker:", self.model_name)
        print("Device:", self.device)
        print("Precision:", self.precision)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(self.model_name)
            .to(
                device=self.device,
                dtype=self.dtype
            )
        )

        self.model.eval()

    @torch.inference_mode()
    def predict(self, pairs):

        scores = []

        for start in range(
            0, len(pairs), self.batch_size
        ):

            batch = pairs[
                start:start + self.batch_size
            ]

            queries = [
                pair[0] for pair in batch
            ]

            documents = [
                pair[1] for pair in batch
            ]

            inputs = self.tokenizer(
                queries,
                documents,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )

            inputs = {
                key: value.to(self.device)
                for key, value in inputs.items()
            }

            outputs = self.model(**inputs)

            batch_scores = (
                outputs.logits
                .reshape(-1)
                .float()
                .cpu()
                .tolist()
            )

            scores.extend(batch_scores)

        return scores

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_k: int = 5
    ) -> list[dict]:

        if not documents or top_k <= 0:
            return []

        pairs = [
            (query, document["content"])
            for document in documents
        ]

        scores = self.predict(pairs)

        results = []

        for document, score in zip(
            documents, scores
        ):

            result = document.copy()

            result["rerank_score"] = float(score)

            results.append(result)

        results.sort(
            key=lambda doc: doc["rerank_score"],
            reverse=True
        )

        return results[:top_k]
