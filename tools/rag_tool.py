from ..rag.retriever import retrieve_context

def search_knowledge_base(query: str) -> str:
    return retrieve_context(query)