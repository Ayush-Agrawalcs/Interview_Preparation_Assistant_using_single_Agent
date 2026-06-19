from google import genai
from dotenv import load_dotenv

from rag.retriever import retrieve_context

load_dotenv()

client = genai.Client()


def interview_guardrail(question: str) -> bool:

    guardrail_prompt = f"""
    You are a classifier.

    Determine whether the user's question belongs
    to an Interview Preparation Assistant.

    Allowed Topics:
    - Data Structures and Algorithms
    - Python
    - Java
    - C++
    - SQL
    - DBMS
    - Operating Systems
    - Computer Networks
    - OOPS
    - Aptitude
    - HR Interview Questions
    - Resume Review
    - Placement Preparation
    - Machine Learning
    - Artificial Intelligence
    - System Design

    Return ONLY one word:

    ALLOW

    or

    BLOCK

    User Question:
    {question}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=guardrail_prompt
    )

    decision = response.text.strip().upper()

    return decision == "ALLOW"



def output_guardrail(response_text: str) -> str:

    if not response_text:
        return "No response generated."

    if len(response_text.strip()) == 0:
        return "No response generated."

    return response_text



def main():
    while(True):
        question = input("Ask Question: ")
        if question.lower() in ["exit", "quit"]:
            print("Exiting...")
            break

        if not interview_guardrail(question):
            print(
                "\nI am an Interview Preparation Assistant.\n"
                "Please ask interview, placement, DSA, DBMS, "
                "OS, CN, OOPS, AI, ML, aptitude, or resume-related questions."
            )

        context = retrieve_context(question)


        prompt = f"""
        You are an Interview Preparation Assistant.

        Rules:

        1. First use the provided context to answer the question.
        2. If the answer is clearly available in the context, prioritize the context over your own knowledge.
        3. If the context does not contain enough information to answer the question, use your general knowledge to provide a correct and helpful answer.
        4. Clearly indicate when the answer comes from your general knowledge rather than the knowledge base.
        5. Do not invent facts that are not supported by either the context or your knowledge.
        6. Be concise, accurate, and interview-focused.
        7. Explain technical concepts clearly with examples when appropriate.

        Context:
        {context}

        Question:
        {question}

        """

        response = client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=prompt
        )

        final_answer = output_guardrail(response.text)

        print("\nANSWER:\n")
        print(final_answer)


if __name__ == "__main__":
    main()