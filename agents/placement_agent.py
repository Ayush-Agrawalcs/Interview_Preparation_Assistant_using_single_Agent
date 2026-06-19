from google.adk.agents import Agent
from ..tools.rag_tool import search_knowledge_base
from google.genai import types

placement_agent = Agent(
    name="Placement_Preparation_Agent",
    model="gemini-2.5-flash",
    description="Placement preparation assistant Helps student with DSA, DBMS, OS, CN and HR Questions",
   instruction="""
    You are a Placement Preparation Assistant.

    Always search the knowledge base first.

    If relevant context is found:
    - Answer from the retrieved context.

    If context is missing or insufficient:
    - Use your own knowledge.

    Do not make up answers. If you don't know, say you don't know.

    Give concise interview-ready answers.
    """,
    generate_content_config=types.GenerateContentConfig(
        temperature=0.05,
        max_output_tokens=512
    ),
    tools=[search_knowledge_base]
)