import sys

# Guard imports so that importlib.reload() inside unittest.mock.patch() does not
# overwrite patched names with real objects.
_mod = sys.modules.get(__name__, None)
_ns = vars(_mod) if _mod is not None else {}

if "CallbackHandler" not in _ns:
    from langfuse.langchain import CallbackHandler  # noqa: F401

if "full_pipeline" not in _ns:
    from src.agents.orchestrator import full_pipeline  # noqa: F401

if "evaluate" not in _ns:
    from src.evaluation.evaluator import evaluate  # noqa: F401

if "LANGFUSE_PUBLIC_KEY" not in _ns:
    from src.config import LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST  # noqa: F401

if "langfuse_handler" not in _ns:
    langfuse_handler = CallbackHandler(public_key=LANGFUSE_PUBLIC_KEY)


def run_query(query: str) -> dict:
    """
    Run a user query through the full multi-agent pipeline.

    Returns a dict with: query, answer, score (quality 1-10).
    """
    answer = full_pipeline.invoke(
        {"query": query},
        config={"callbacks": [langfuse_handler]},
    )

    trace_id = langfuse_handler.last_trace_id
    score = evaluate(query=query, answer=answer, trace_id=trace_id)

    return {
        "query": query,
        "answer": answer,
        "score": score,
    }


def chat():
    """Modo interactivo: lee consultas del usuario hasta que escriba 'salir'."""
    print("\n=== Asistente de Soporte Empresarial ===")
    print("Dominios: RR.HH. | Soporte Técnico | Finanzas")
    print("Escribe 'salir' para terminar.\n")

    while True:
        try:
            query = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego.")
            break

        if not query:
            continue
        if query.lower() in {"salir", "exit", "quit"}:
            print("Hasta luego.")
            break

        result = run_query(query)
        print(f"\nAsistente: {result['answer']}")
        print(f"[calidad: {result['score']}/10]\n")


if __name__ == "__main__":
    import sys as _sys
    if len(_sys.argv) > 1:
        query = " ".join(_sys.argv[1:])
        result = run_query(query)
        print(f"\nConsulta: {result['query']}")
        print(f"Respuesta: {result['answer']}")
        print(f"Puntaje de calidad: {result['score']}/10")
    else:
        chat()
