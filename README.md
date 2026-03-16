# Sistema Multi-Agente de Routing Inteligente

Sistema de routing inteligente que clasifica consultas de soporte por departamento y las dirige a agentes RAG especializados usando LangGraph + Langfuse.

## Arquitectura

```
Consulta → Orquestador (classify node) → StateGraph routing → Agente RAG (HR/Tech/Finance)
                                                               ↓
                                               Evaluador de calidad → Langfuse Score API
```

## Requisitos previos

- Python 3.10+
- Cuenta OpenAI con acceso a GPT-4o-mini y text-embedding-3-small
- Cuenta Langfuse (gratuita en cloud.langfuse.com)

## Instalación

1. Clonar el repositorio:
```bash
git clone <repo-url>
cd <repo-dir>
```

2. Crear y activar el entorno virtual:
```bash
python3 -m venv .venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows
```

3. Instalar dependencias:
```bash
pip install -r requirements.txt
```

4. Configurar variables de entorno:
```bash
cp .env.example .env
# Editar .env con tus claves reales
```

> **Nota:** En `LANGFUSE_HOST` usa solo `https://` (sin doble protocolo).
> Ejemplo correcto: `LANGFUSE_HOST=https://us.cloud.langfuse.com`

## Construcción de índices FAISS

Antes de ejecutar el sistema, construye los índices vectoriales:

```bash
python scripts/build_indexes.py
```

Esto procesa los documentos en `data/{hr,tech,finance}_docs/` y crea los índices en `data/{hr,tech,finance}_index/`.

## Uso desde Python

```python
from src.main import run_query

result = run_query("¿Cuántos días de vacaciones tengo?")
print(result["answer"])
print(f"Puntaje de calidad: {result['score']}/10")
```

## Notebook interactivo

```bash
jupyter notebook multi_agent_system.ipynb
```

Ejecuta las celdas en orden. La primera celda (`Cell 2`) configura el `sys.path` necesario para importar desde `src/`:

```python
import sys, os
sys.path.insert(0, os.path.abspath(".."))
```

## Tests

```bash
# Con el entorno virtual activo:
pytest tests/ -v

# Sin activar (usando ruta directa):
.venv/bin/pytest tests/ -v
```

## Estructura del proyecto

```
src/
├── agents/
│   ├── orchestrator.py   # Clasificación + routing condicional
│   ├── hr_agent.py       # RAG para RR.HH.
│   ├── tech_agent.py     # RAG para IT/Soporte
│   └── finance_agent.py  # RAG para Finanzas
├── rag/
│   └── vector_store.py   # Carga de índices FAISS
├── evaluation/
│   └── evaluator.py      # Evaluador con Langfuse Score API
├── config.py             # Variables de entorno
└── main.py               # Entry point

data/
├── hr_docs/              # Documentación de RR.HH. en español
├── tech_docs/            # Documentación técnica en español
└── finance_docs/         # Documentación financiera en español

scripts/
└── build_indexes.py      # Constructor de índices FAISS

multi_agent_system.ipynb      # Demo interactivo
```

## Observabilidad con Langfuse

Cada consulta genera un trace completo en Langfuse con spans para:
- Clasificación de intención
- Recuperación de documentos (RAG)
- Generación de respuesta
- Score de calidad (1-10)

Accede a los traces en: https://cloud.langfuse.com

## Compatibilidad de versiones

Este proyecto fue desarrollado y probado con:
- `langfuse>=3.0` — usa `CallbackHandler` desde `langfuse.langchain`, propiedad `last_trace_id` y método `create_score()`
- `langgraph>=0.2` — `StateGraph` para routing multi-agente
- `langchain>=0.2`, `langchain-openai>=0.1`, `langchain-community>=0.2`
- Python 3.13

## Limitaciones conocidas

- Los índices FAISS son locales; el sistema debe ser inicializado con `build_indexes.py` antes del primer uso.
- El evaluador usa el mismo modelo (GPT-4o-mini) que los agentes RAG; un modelo más potente mejoraría la evaluación.
- No hay memoria conversacional; cada consulta es independiente.
