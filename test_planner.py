
from agents.planner import create_research_plan


question = """
How do transformer architectures benefit from
GPU acceleration and mixed-precision training?
"""

queries = create_research_plan(question)

print("Original question:", question)

print("\nGenerated research plan:")

for i, query in enumerate(queries, start=1):

    print(f"{i}. {query}")
