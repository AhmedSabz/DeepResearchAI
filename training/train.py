
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

from sentence_transformers import CrossEncoder

from training.baseline import (
    load_validation_data,
    evaluate_model
)


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"

TRAIN_PATH = Path(
    "data/processed/train_pairs.jsonl"
)

VALIDATION_PATH = Path(
    "data/processed/validation_pairs.jsonl"
)

MODEL_DIR = Path("models/finetuned-reranker")

RESULTS_DIR = Path("evaluation/results")

SEED = 42
EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
MAX_LENGTH = 256

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = DEVICE.type == "cuda"


def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


class ResearchDataset(Dataset):

    def __init__(self, path):

        self.examples = []

        with open(path, encoding="utf-8") as file:

            for line in file:

                self.examples.append(
                    json.loads(line)
                )

    def __len__(self):

        return len(self.examples)

    def __getitem__(self, index):

        item = self.examples[index]

        return {
            "query": item["query"],
            "document": item["document"],
            "label": item["label"]
        }


def create_collate_function(tokenizer):

    def collate(batch):

        queries = [
            item["query"] for item in batch
        ]

        documents = [
            item["document"] for item in batch
        ]

        inputs = tokenizer(
            queries,
            documents,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        inputs["labels"] = torch.tensor(
            [item["label"] for item in batch],
            dtype=torch.float32
        )

        return inputs

    return collate



def train_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    criterion,
    scaler
):

    model.train()

    total_loss = 0.0
    total_examples = 0

    for step, batch in enumerate(loader, start=1):

        labels = batch.pop("labels").to(DEVICE)

        inputs = {
            key: value.to(DEVICE)
            for key, value in batch.items()
        }

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_AMP
        ):

            outputs = model(**inputs)

            logits = outputs.logits.reshape(-1)

            loss = criterion(logits, labels)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        previous_scale = scaler.get_scale()

        scaler.step(optimizer)
        scaler.update()

        if scaler.get_scale() >= previous_scale:
            scheduler.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_examples += batch_size

        if step % 25 == 0:

            print(
                f"Batch {step}/{len(loader)} "
                f"| Loss: {loss.item():.4f}",
                flush=True
            )

    return total_loss / total_examples




@torch.no_grad()
def validate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    total_examples = 0

    for batch in loader:

        labels = batch.pop("labels").to(DEVICE)

        inputs = {
            key: value.to(DEVICE)
            for key, value in batch.items()
        }

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_AMP
        ):

            outputs = model(**inputs)

            logits = outputs.logits.reshape(-1)

            loss = criterion(logits, labels)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_examples += batch_size

    return total_loss / total_examples



def main():

    set_seed()

    assert torch.cuda.is_available(), (
        "Enable a GPU runtime before training."
    )

    MODEL_DIR.mkdir(
        parents=True, exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    print("Device:", DEVICE)
    print("GPU:", torch.cuda.get_device_name(0))

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=1
    ).to(DEVICE)

    train_dataset = ResearchDataset(TRAIN_PATH)

    validation_dataset = ResearchDataset(
        VALIDATION_PATH
    )

    collate = create_collate_function(tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate
    )

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    total_steps = len(train_loader) * EPOCHS

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )

    criterion = nn.BCEWithLogitsLoss()

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )

    history = []
    best_val_loss = float("inf")

    torch.cuda.reset_peak_memory_stats()

    print("\nTraining examples:", len(train_dataset))
    print("Validation examples:", len(validation_dataset))
    print("Total optimization steps:", total_steps)

    for epoch in range(EPOCHS):

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        start = time.perf_counter()

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            criterion,
            scaler
        )

        val_loss = validate(
            model,
            validation_loader,
            criterion
        )

        elapsed = time.perf_counter() - start

        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "time_seconds": elapsed,
            "learning_rate": optimizer.param_groups[0]["lr"]
        }

        history.append(record)

        print(f"Training loss: {train_loss:.4f}")
        print(f"Validation loss: {val_loss:.4f}")
        print(f"Epoch duration: {elapsed:.2f}s")

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)

            print("Best checkpoint saved.")

        with open(
            RESULTS_DIR / "training_history.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(history, file, indent=4)

    print("\nTraining complete.")

    print(
        "Peak GPU memory:",
        torch.cuda.max_memory_allocated() / 1024**2,
        "MB"
    )

    # Release the training model before evaluation.
    del optimizer, scheduler, model

    torch.cuda.empty_cache()

    print("\nEvaluating best checkpoint...")

    finetuned_model = CrossEncoder(
        str(MODEL_DIR),
        device="cuda",
        max_length=MAX_LENGTH
    )

    results = evaluate_model(
        finetuned_model,
        load_validation_data()
    )

    print("\nFINE-TUNED VALIDATION RESULTS\n")

    for metric, value in results.items():

        print(f"{metric}: {value:.4f}")

    with open(
        RESULTS_DIR / "finetuned_validation.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)


if __name__ == "__main__":

    main()
