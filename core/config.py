
import os
from pathlib import Path

import torch
from dotenv import load_dotenv


load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PRETRAINED_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L6-v2"
)

FINETUNED_MODEL = (
    PROJECT_ROOT / "models" / "finetuned-reranker"
)


def get_device():

    requested = os.getenv(
        "RERANKER_DEVICE", "auto"
    ).lower()

    if requested == "auto":
        return (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    if requested not in {"cpu", "cuda"}:
        raise ValueError("Invalid reranker device.")

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    return requested


def get_precision(device):

    precision = os.getenv(
        "RERANKER_PRECISION", "fp32"
    ).lower()

    if precision not in {"fp16", "fp32"}:
        raise ValueError("Invalid reranker precision.")

    if device == "cpu":
        return "fp32"

    return precision


def get_model_path():

    if (
        (FINETUNED_MODEL / "config.json").exists()
        and (
            (FINETUNED_MODEL / "model.safetensors").exists()
            or (FINETUNED_MODEL / "pytorch_model.bin").exists()
        )
    ):

        return str(FINETUNED_MODEL)

    return PRETRAINED_MODEL


DEVICE = get_device()

PRECISION = get_precision(DEVICE)

MODEL_PATH = get_model_path()

BATCH_SIZE = int(
    os.getenv(
        "RERANKER_BATCH_SIZE",
        "32" if DEVICE == "cuda" else "8"
    )
)

if BATCH_SIZE <= 0:
    raise ValueError("Batch size must be positive.")

MAX_LENGTH = 256


def print_config():

    print("\nDeepResearch AI Configuration")
    print("Device:", DEVICE)
    print("Precision:", PRECISION)
    print("Model:", MODEL_PATH)
    print("Batch size:", BATCH_SIZE)
    print("Maximum sequence length:", MAX_LENGTH)
