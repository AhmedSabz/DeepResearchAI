
from core.llm import generate_response


def main():
    print("Welcome to DeepResearch AI")

    question = input("Enter your research question: ")

    print("\nGenerating response...\n")

    response = generate_response(question)

    print(response)


if __name__ == "__main__":
    main()
