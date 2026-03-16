import json
import sys
from langchain_core.messages import HumanMessage
from src.config import LLM_MODEL, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST

# Guard imports so that importlib.reload() inside unittest.mock.patch() does not
# overwrite the patched names with the real classes.
if "ChatOpenAI" not in vars(sys.modules.get(__name__, type("", (), {})())):
    from langchain_openai import ChatOpenAI  # noqa: F401 – kept as module-level name

if "Langfuse" not in vars(sys.modules.get(__name__, type("", (), {})())):
    from langfuse import Langfuse  # noqa: F401 – kept as module-level name

_EVAL_PROMPT_TEMPLATE = """Evalúa la siguiente respuesta de un sistema de soporte empresarial.

Consulta original del usuario:
{query}

Respuesta generada por el sistema:
{answer}

Evalúa la respuesta en estas tres dimensiones:
1. Relevancia: ¿La respuesta aborda directamente la consulta?
2. Completitud: ¿La respuesta es suficientemente completa?
3. Precisión: ¿La respuesta parece correcta y sin contradicciones?

Responde ÚNICAMENTE con un JSON válido con este formato exacto:
{{"score": <número entre 1 y 10>, "justification": "<justificación breve en español>"}}

No incluyas texto fuera del JSON.
"""

_llm = ChatOpenAI(model=LLM_MODEL, temperature=0)
_langfuse = Langfuse(
    public_key=LANGFUSE_PUBLIC_KEY,
    secret_key=LANGFUSE_SECRET_KEY,
    host=LANGFUSE_HOST,
)


def evaluate(query: str, answer: str, trace_id: str) -> float:
    """Score a RAG response (1-10) and post it to Langfuse. Returns the score."""
    prompt = _EVAL_PROMPT_TEMPLATE.format(query=query, answer=answer)

    try:
        response = _llm.invoke([HumanMessage(content=prompt)])
        data = json.loads(response.content)
        score = float(data["score"])
        score = max(1.0, min(10.0, score))
        justification = data.get("justification", "")
    except (json.JSONDecodeError, KeyError, ValueError):
        score = 5.0
        justification = "Error al parsear la evaluación del LLM."

    _langfuse.create_score(
        trace_id=trace_id,
        name="quality_score",
        value=score,
        comment=justification,
    )

    return score
