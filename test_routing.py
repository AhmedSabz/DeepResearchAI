
from workflows.graph import (
    decide_next_step,
    route_after_reflection
)


state = {
    "verification_score": 1.0,
    "verified_claims": [{"claim": "Example claim"}],
    "knowledge_gaps": [],
    "research_round": 1,
    "max_rounds": 3
}

# Test sufficient evidence
assert decide_next_step(state) == "generation"

# Test insufficient evidence
state["verification_score"] = 0.5
assert decide_next_step(state) == "reflection"

# Test missing information
state["verification_score"] = 1.0
state["knowledge_gaps"] = ["Missing performance data"]
assert decide_next_step(state) == "reflection"

# Test research budget exhaustion
state["research_round"] = 3
assert decide_next_step(state) == "generation"

# Test follow-up routing
assert route_after_reflection({
    "research_queries": ["GPU performance"]
}) == "research"

assert route_after_reflection({
    "research_queries": []
}) == "generation"

print("\nAll routing tests passed.")
