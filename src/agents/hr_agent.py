from langchain_openai import ChatOpenAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from src.rag.vector_store import get_retriever
from src.config import LLM_MODEL

_SYSTEM_PROMPT = """Eres un asistente especializado en Recursos Humanos de la empresa.
Responde únicamente basándote en la siguiente documentación interna de RR.HH.
Si la respuesta no está en la documentación, di que no tienes esa información.

Documentación disponible:
{context}
"""

_prompt = ChatPromptTemplate.from_messages([
    ("system", _SYSTEM_PROMPT),
    ("human", "{input}"),
])

_llm = ChatOpenAI(model=LLM_MODEL, temperature=0)
_retriever = get_retriever("hr")
_rag_chain = create_retrieval_chain(
    _retriever,
    create_stuff_documents_chain(_llm, _prompt),
)

# Input: {"query": str}  →  Output: str (answer only)
hr_chain = (
    (lambda x: {"input": x["query"]})
    | _rag_chain
    | (lambda x: x["answer"])
)
