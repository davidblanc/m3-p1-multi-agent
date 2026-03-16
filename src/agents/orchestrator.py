from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.config import LLM_MODEL

VALID_INTENTS = {"hr", "tech", "finance", "unknown"}
_ROUTABLE_INTENTS = VALID_INTENTS - {"unknown"}

_FALLBACK_MESSAGE = (
    "Lo siento, no puedo responder esta consulta. "
    "Por favor contacta al equipo de soporte directamente para que te puedan ayudar."
)

_CLASSIFY_PROMPT = PromptTemplate.from_template(
    """Eres un clasificador experto en consultas de soporte empresarial.

Clasifica la siguiente consulta de soporte en una de estas categorías:
- hr: Preguntas sobre Recursos Humanos (vacaciones, salarios, beneficios, contratos, onboarding, políticas de personal)
- tech: Preguntas sobre Soporte Técnico e IT (VPN, contraseñas, equipos, software, problemas técnicos)
- finance: Preguntas sobre Finanzas y Contabilidad (reembolsos, facturas, nómina, presupuestos, gastos)
- unknown: La consulta no pertenece a ninguna de las categorías anteriores

Responde ÚNICAMENTE con una de estas palabras exactas: hr, tech, finance, unknown

Consulta: {query}

Categoría:"""
)


class AgentState(TypedDict):
    query: str
    intent: str
    answer: str


def build_graph(hr, tech, finance, classifier):
    """Factory: build and compile the routing graph with injectable chains.

    Parameters
    ----------
    hr, tech, finance : callables with .invoke({"query": str}) -> str
    classifier        : callable with .invoke({"query": str}) -> str (the intent label)

    Returns the compiled LangGraph graph.
    """

    def classify(state: AgentState) -> dict:
        raw = classifier.invoke({"query": state["query"]})
        return {"intent": raw.strip().lower()}

    def hr_node(state: AgentState) -> dict:
        return {"answer": hr.invoke({"query": state["query"]})}

    def tech_node(state: AgentState) -> dict:
        return {"answer": tech.invoke({"query": state["query"]})}

    def finance_node(state: AgentState) -> dict:
        return {"answer": finance.invoke({"query": state["query"]})}

    def unknown_node(state: AgentState) -> dict:
        return {"answer": _FALLBACK_MESSAGE}

    def route_intent(state: AgentState) -> str:
        intent = state["intent"]
        if intent in _ROUTABLE_INTENTS:
            return intent
        return "unknown"

    graph = StateGraph(AgentState)
    graph.add_node("classify", classify)
    graph.add_node("hr", hr_node)
    graph.add_node("tech", tech_node)
    graph.add_node("finance", finance_node)
    graph.add_node("unknown", unknown_node)

    graph.set_entry_point("classify")
    graph.add_conditional_edges("classify", route_intent)
    graph.add_edge("hr", END)
    graph.add_edge("tech", END)
    graph.add_edge("finance", END)
    graph.add_edge("unknown", END)

    return graph.compile()


def _build_production_graph():
    """Build the graph with production chains (lazy-imported to avoid side effects)."""
    from src.agents.hr_agent import hr_chain
    from src.agents.tech_agent import tech_chain
    from src.agents.finance_agent import finance_chain

    llm = ChatOpenAI(model=LLM_MODEL, temperature=0)
    classifier = _CLASSIFY_PROMPT | llm | StrOutputParser()
    return build_graph(hr_chain, tech_chain, finance_chain, classifier)


class _LazyPipeline:
    """Proxy that defers graph construction until first use."""

    def __init__(self):
        self._pipeline = None

    def _load(self):
        if self._pipeline is None:
            self._pipeline = _build_production_graph()
        return self._pipeline

    def invoke(self, *args, **kwargs):
        state = self._load().invoke(*args, **kwargs)
        return state["answer"]


full_pipeline = _LazyPipeline()
