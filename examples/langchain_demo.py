"""
LangChain Demo — Chat interactivo en terminal
Cubre: Chains, Memoria, Output Parsers, Tools y RAG persistente con ChromaDB

Uso:
    python3 examples/langchain_demo.py

Comandos disponibles dentro del chat:
    /help       — muestra esta ayuda
    /modo       — cambia de modo (chat / rag / parser / tools)
    /historia   — muestra el historial de la conversación actual
    /limpiar    — reinicia el historial
    /salir      — termina la sesión
"""

import os
import sys
import textwrap
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Validación de API key antes de importar lo pesado
# ---------------------------------------------------------------------------
if not os.environ.get("OPENAI_API_KEY"):
    print("\n[ERROR] No se encontró OPENAI_API_KEY en el entorno.")
    print("  Crea un archivo .env en la raíz del repo con:")
    print("  OPENAI_API_KEY=sk-...\n")
    sys.exit(1)

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Modelo base (compartido por todos los modos)
# ---------------------------------------------------------------------------
LLM = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
LLM_PRECISE = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# ---------------------------------------------------------------------------
# MODO 1 — CHAT CON MEMORIA
# ---------------------------------------------------------------------------

SYSTEM_CHAT = (
    "Eres un asistente educativo experto en LangChain y LLMs. "
    "Respondes en español, de forma clara y concisa. "
    "Recuerdas todo lo que el usuario te ha dicho en esta sesión."
)

_chat_history: list = [SystemMessage(content=SYSTEM_CHAT)]


def chat_responder(user_input: str) -> str:
    """Chain simple: historial + input → respuesta → agrega al historial."""
    _chat_history.append(HumanMessage(content=user_input))
    response: AIMessage = LLM.invoke(_chat_history)
    _chat_history.append(response)
    return response.content


def chat_historia() -> str:
    lines = []
    for msg in _chat_history[1:]:  # saltamos el system
        role = "Tu" if isinstance(msg, HumanMessage) else "Asistente"
        lines.append(f"  [{role}] {msg.content[:120]}{'...' if len(msg.content) > 120 else ''}")
    return "\n".join(lines) if lines else "  (historial vacío)"


def chat_limpiar():
    global _chat_history
    _chat_history = [SystemMessage(content=SYSTEM_CHAT)]


# ---------------------------------------------------------------------------
# MODO 2 — RAG PERSISTENTE CON CHROMADB
# ---------------------------------------------------------------------------

CHROMA_DIR = Path(__file__).parent / "data" / "chroma_db"
CHROMA_COLLECTION = "langchain_docs"

_rag_chain = None
_rag_listo = False


def _construir_rag():
    """Conecta al índice ChromaDB existente (creado con ingest.py) y arma el pipeline RAG."""
    global _rag_chain, _rag_listo

    try:
        from langchain_chroma import Chroma
    except ImportError:
        return (
            "[ERROR] Falta el paquete ChromaDB.\n"
            "  Instala con: pip install langchain-chroma chromadb"
        )

    if not CHROMA_DIR.exists():
        return (
            "[ERROR] El índice RAG no existe todavía.\n"
            "  Genera el índice primero con:\n"
            "    python3 examples/ingest.py"
        )

    print("  Conectando al índice ChromaDB persistente...")

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = Chroma(
        collection_name=CHROMA_COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    prompt_rag = ChatPromptTemplate.from_template(
        "Eres un asistente experto en LangChain. Usa el siguiente contexto como fuente principal.\n"
        "Si el contexto contiene información relevante, basate en él para responder.\n"
        "Si el contexto no contiene nada relacionado con la pregunta, indícalo brevemente.\n"
        "Responde en español, de forma clara y concisa.\n\n"
        "Contexto:\n{contexto}\n\n"
        "Pregunta: {pregunta}\n\n"
        "Respuesta:"
    )

    def _formatear(docs):
        return "\n\n---\n\n".join(d.page_content for d in docs)

    _rag_chain = (
        {"contexto": retriever | _formatear, "pregunta": RunnablePassthrough()}
        | prompt_rag
        | LLM_PRECISE
        | StrOutputParser()
    )
    _rag_listo = True
    return None  # sin error


def rag_responder(pregunta: str) -> str:
    global _rag_listo
    if not _rag_listo:
        error = _construir_rag()
        if error:
            return error
    return _rag_chain.invoke(pregunta)


# ---------------------------------------------------------------------------
# MODO 3 — OUTPUT PARSER (Pydantic)
# ---------------------------------------------------------------------------

class ConceptoLangChain(BaseModel):
    nombre: str = Field(description="Nombre del concepto de LangChain")
    descripcion: str = Field(description="Descripción en una oración")
    cuando_usarlo: str = Field(description="Cuándo aplicar este concepto")
    ejemplo_codigo: str = Field(description="Un snippet de código Python de ejemplo (máx 3 líneas)")
    nivel_dificultad: str = Field(description="Básico, Intermedio o Avanzado")


def parser_responder(concepto: str) -> str:
    """Solicita información estructurada sobre un concepto de LangChain."""
    from langchain_core.output_parsers import PydanticOutputParser

    parser = PydanticOutputParser(pydantic_object=ConceptoLangChain)

    prompt = ChatPromptTemplate.from_template(
        "Explica el siguiente concepto de LangChain de forma técnica y práctica.\n\n"
        "Concepto: {concepto}\n\n"
        "{format_instructions}"
    )

    chain = prompt | LLM_PRECISE | parser

    try:
        resultado: ConceptoLangChain = chain.invoke(
            {
                "concepto": concepto,
                "format_instructions": parser.get_format_instructions(),
            }
        )
        return (
            f"\n  Concepto:      {resultado.nombre}\n"
            f"  Descripcion:   {resultado.descripcion}\n"
            f"  Cuando usarlo: {resultado.cuando_usarlo}\n"
            f"  Dificultad:    {resultado.nivel_dificultad}\n"
            f"\n  Ejemplo de codigo:\n"
            + textwrap.indent(resultado.ejemplo_codigo, "    ")
        )
    except Exception as e:
        return f"[ERROR al parsear] {e}"


# ---------------------------------------------------------------------------
# MODO 4 — TOOLS + AGENT
# ---------------------------------------------------------------------------

@tool
def buscar_concepto_langchain(termino: str) -> str:
    """Busca la definición de un componente o concepto de LangChain.

    Args:
        termino: Nombre del componente (ej: 'LCEL', 'retriever', 'embeddings')
    """
    definiciones = {
        "lcel": "LangChain Expression Language — sistema de pipes (|) para componer chains declarativamente.",
        "retriever": "Componente que busca documentos relevantes en un vector store dado una query.",
        "embeddings": "Representación numérica del significado de un texto, usada para búsqueda semántica.",
        "chain": "Secuencia de operaciones conectadas con LCEL: prompt | llm | parser.",
        "agent": "LLM que razona sobre qué tools usar dinámicamente hasta completar la tarea.",
        "tool": "Función Python con @tool que el LLM puede invocar cuando lo necesita.",
        "memory": "Componente que almacena el historial de conversación entre turnos.",
        "rag": "Retrieval-Augmented Generation — darle contexto real al LLM antes de responder.",
        "prompt": "Plantilla de texto con variables que se formatea antes de enviarse al LLM.",
        "parser": "Componente que convierte la respuesta del LLM en datos estructurados (JSON, Pydantic).",
        "faiss": "Vector store local creado por Meta, ideal para desarrollo sin servidor.",
        "pgvector": "Extensión de PostgreSQL para almacenar y buscar embeddings, usada en Supabase.",
    }
    clave = termino.lower().strip()
    for k, v in definiciones.items():
        if clave in k or k in clave:
            return f"{k.upper()}: {v}"
    return f"No tengo definición de '{termino}'. Intenta con: {', '.join(definiciones.keys())}"


@tool
def calcular(expresion: str) -> str:
    """Evalúa una expresión matemática simple.

    Args:
        expresion: Expresión matemática (ej: '1536 * 4', '100 / 0.002')
    """
    try:
        allowed = set("0123456789+-*/(). ")
        if not all(c in allowed for c in expresion):
            return "Solo se permiten operaciones aritméticas básicas."
        resultado = eval(expresion)  # noqa: S307
        return f"{expresion} = {resultado}"
    except Exception as e:
        return f"Error al calcular: {e}"


@tool
def comparar_componentes(componente_a: str, componente_b: str) -> str:
    """Compara dos componentes de LangChain explicando sus diferencias y casos de uso.

    Args:
        componente_a: Primer componente (ej: 'Chain')
        componente_b: Segundo componente (ej: 'Agent')
    """
    prompt_compare = ChatPromptTemplate.from_template(
        "Compara brevemente {a} vs {b} en el contexto de LangChain. "
        "Menciona: qué es cada uno, cuándo usar cada uno, y una diferencia clave. "
        "Responde en español, máximo 5 líneas."
    )
    chain = prompt_compare | LLM_PRECISE | StrOutputParser()
    return chain.invoke({"a": componente_a, "b": componente_b})


def _crear_agent_executor():
    import warnings
    from langchain_core.messages import SystemMessage as _SysMsg
    from langgraph.prebuilt import create_react_agent

    tools = [buscar_concepto_langchain, calcular, comparar_componentes]

    system_prompt = _SysMsg(
        content=(
            "Eres un experto en LangChain. Usa las herramientas disponibles cuando necesites "
            "buscar información, calcular algo, o comparar componentes. "
            "Responde siempre en español."
        )
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return create_react_agent(LLM_PRECISE, tools, prompt=system_prompt)


_agent_executor: Optional[object] = None


def tools_responder(user_input: str) -> str:
    global _agent_executor
    if _agent_executor is None:
        try:
            _agent_executor = _crear_agent_executor()
        except ImportError:
            return "[ERROR] Instala langgraph con: pip install langgraph"

    result = _agent_executor.invoke({"messages": [("human", user_input)]})
    return result["messages"][-1].content


# ---------------------------------------------------------------------------
# INTERFAZ DE TERMINAL
# ---------------------------------------------------------------------------

MODOS = {
    "chat": {
        "descripcion": "Chat con memoria — el asistente recuerda la conversación",
        "comando": chat_responder,
    },
    "rag": {
        "descripcion": "RAG persistente — pregunta sobre los docs de LangChain indexados con ChromaDB",
        "comando": rag_responder,
    },
    "parser": {
        "descripcion": "Output Parser — escribe un concepto y recibes datos estructurados (Pydantic)",
        "comando": parser_responder,
    },
    "tools": {
        "descripcion": "Agent con Tools — el LLM decide qué herramienta usar para responder",
        "comando": tools_responder,
    },
}

MODO_INICIAL = "chat"

SEPARADOR = "─" * 60
BANNER = f"""
{SEPARADOR}
  LangChain Demo — Chat Interactivo en Terminal
{SEPARADOR}
  Modos disponibles:
  {''.join(f'{chr(10)}  [{k}]  {v["descripcion"]}' for k, v in MODOS.items())}

  Comandos: /help  /modo <nombre>  /historia  /limpiar  /salir
{SEPARADOR}
"""


def _wrap(text: str, width: int = 80, prefix: str = "  ") -> str:
    """Formatea la respuesta con sangría."""
    lines = text.splitlines()
    result = []
    for line in lines:
        if len(line) <= width - len(prefix):
            result.append(prefix + line)
        else:
            wrapped = textwrap.wrap(line, width=width - len(prefix))
            result.extend(prefix + w for w in wrapped)
    return "\n".join(result)


def _mostrar_ayuda(modo_actual: str):
    print(f"\n  Modo actual: [{modo_actual}]")
    print(f"  {MODOS[modo_actual]['descripcion']}\n")
    print("  Comandos disponibles:")
    print("    /help              — esta ayuda")
    print("    /modo <nombre>     — cambia de modo (chat, rag, parser, tools)")
    print("    /historia          — muestra el historial del chat")
    print("    /limpiar           — limpia el historial del chat")
    print("    /salir             — termina la sesión")
    print()


def _cambiar_modo(partes: list, modo_actual: str) -> str:
    if len(partes) < 2:
        print(f"\n  Modos disponibles: {', '.join(MODOS.keys())}")
        return modo_actual
    nuevo = partes[1].lower()
    if nuevo not in MODOS:
        print(f"\n  Modo '{nuevo}' no existe. Opciones: {', '.join(MODOS.keys())}")
        return modo_actual
    print(f"\n  Cambiando a modo [{nuevo}] — {MODOS[nuevo]['descripcion']}")
    return nuevo


def main():
    print(BANNER)
    modo = MODO_INICIAL
    print(f"  Modo inicial: [{modo}] — escribe /modo <nombre> para cambiar\n")

    while True:
        try:
            prompt_label = f"[{modo}] Tu: "
            user_input = input(prompt_label).strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  Sesión finalizada.")
            break

        if not user_input:
            continue

        # Comandos especiales
        if user_input.startswith("/"):
            partes = user_input.split()
            cmd = partes[0].lower()

            if cmd == "/salir":
                print("\n  Hasta pronto.")
                break
            elif cmd == "/help":
                _mostrar_ayuda(modo)
            elif cmd == "/modo":
                modo = _cambiar_modo(partes, modo)
            elif cmd == "/historia":
                print(f"\n  Historial del chat:\n{chat_historia()}\n")
            elif cmd == "/limpiar":
                chat_limpiar()
                print("\n  Historial limpiado.\n")
            else:
                print(f"\n  Comando desconocido: {cmd}. Usa /help.\n")
            continue

        # Procesamiento según modo
        print()
        try:
            respuesta = MODOS[modo]["comando"](user_input)
            print(f"  Asistente:\n{_wrap(respuesta)}\n")
        except Exception as e:
            print(f"  [ERROR] {e}\n")


if __name__ == "__main__":
    main()
