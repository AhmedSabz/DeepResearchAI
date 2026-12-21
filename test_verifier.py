
from agents.verifier import verify_claims


context = """
Source [1]:
CUDA enables parallel computing on NVIDIA GPUs.

Source [2]:
Mixed-precision training can reduce GPU memory
consumption by using lower numerical precision.
"""

claims = [
    "CUDA enables parallel GPU computing.",
    "Mixed precision reduces memory consumption.",
    "CUDA guarantees 100% model accuracy.",
    "Mixed precision eliminates all training errors."
]

result = verify_claims(
    claims,
    context,
    source_count=2
)

print(result)
