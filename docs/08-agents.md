# 08 — Agents

> **Objetivo:** Construir un agente que **decide** qué herramientas usar para resolver un problema.

---

## 🎯 ¿Qué Diferencia un Agent de un Chain?

| Chain | Agent |
|-------|-------|
| Flujo fijo: A → B → C | Flujo dinámico: el LLM decide |
| Tú defines los pasos | El LLM elige qué tools usar |
| Predecible | Adaptable |

```mermaid
graph TD
    A[❓ Pregunta del usuario] --> B{🤖 Agent}
    B -->|necesita datos| C[🔧 Tool: buscar en DB]
    B -->|necesita cálculo| D[🔧 Tool: calculadora]
    B -->|ya tiene todo| E[📝 Respuesta final]
    C --> B
    D --> B
```

> 💡 Un Agent es un LLM que **razona** sobre qué hacer, ejecuta tools, observa resultados, y repite hasta tener la respuesta.

---

## 🧠 El Patrón ReAct

Los agents modernos usan el patrón **ReAct** (Reasoning + Acting):

```
Pensamiento: Necesito buscar el precio de bitcoin
Acción:      obtener_precio_crypto("bitcoin")
Observación: $67,234.50
Pensamiento: Ya tengo el precio, puedo responder
Respuesta:   Bitcoin cuesta $67,234.50 USD ahora
```

---

## 🚀 Ejemplo 1: Agent Básico

```python
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# 1. Definir tools
@tool
def buscar_clima(ciudad: str) -> str:
    """Busca el clima actual de una ciudad."""
    # Simulado — en producción usarías una API real
    climas = {
        "bogota": "☁️ 14°C, nublado",
        "medellin": "🌤️ 24°C, parcialmente nublado",
        "cartagena": "☀️ 32°C, soleado"
    }
    return climas.get(ciudad.lower(), f"No tengo datos de {ciudad}")

@tool
def calcular(expresion: str) -> str:
    """Calcula una expresión matemática. Ejemplo: '2 + 2', '100 * 0.19'"""
    try:
        resultado = eval(expresion)
        return f"Resultado: {resultado}"
    except Exception as e:
        return f"Error: {e}"

# 2. Setup del modelo
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 3. Prompt del agent
prompt = ChatPromptTemplate.from_messages([
    ("system", "Eres un asistente útil. Usa las herramientas disponibles cuando lo necesites."),
    MessagesPlaceholder("chat_history", optional=True),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

# 4. Crear el agent
agent = create_tool_calling_agent(llm, [buscar_clima, calcular], prompt)
executor = AgentExecutor(agent=agent, tools=[buscar_clima, calcular], verbose=True)

# 5. Ejecutar
resultado = executor.invoke({"input": "¿Cuál es el clima en Medellín?"})
print(resultado["output"])
```

**Output con `verbose=True`:**
```
> Entering new AgentExecutor chain...
Invoking: `buscar_clima` with `{'ciudad': 'medellin'}`
🌤️ 24°C, parcialmente nublado
El clima en Medellín es 24°C y parcialmente nublado 🌤️
> Finished chain.
```

---

## 🚀 Ejemplo 2: Agent con Supabase

```python
from supabase import create_client
import os

supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])

@tool
def buscar_productos(categoria: str) -> str:
    """Busca productos en el catálogo por categoría."""
    resultado = supabase.table("productos") \
        .select("nombre, precio, stock") \
        .eq("categoria", categoria) \
        .limit(5) \
        .execute()
    
    if not resultado.data:
        return f"No hay productos en la categoría: {categoria}"
    
    productos = "\n".join(
        f"- {p['nombre']}: ${p['precio']} ({p['stock']} en stock)" 
        for p in resultado.data
    )
    return f"Productos en {categoria}:\n{productos}"

@tool
def crear_pedido(producto_id: int, cantidad: int) -> str:
    """Crea un pedido para un producto específico.
    
    Args:
        producto_id: ID del producto
        cantidad: Cantidad a pedir
    """
    resultado = supabase.table("pedidos").insert({
        "producto_id": producto_id,
        "cantidad": cantidad,
        "estado": "pendiente"
    }).execute()
    
    return f"✅ Pedido creado: {resultado.data[0]['id']}"

# Agent con tools de Supabase
tools = [buscar_productos, crear_pedido, calcular]
agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# El agent decide qué tools usar
resultado = executor.invoke({
    "input": "Busca laptops disponibles y dime cuánto cuesta comprar 3 de la más barata"
})
```

---

## 🚀 Ejemplo 3: Agent con Memoria

```python
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# Almacén de memorias por sesión
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

# Agent con memoria
agent_con_memoria = RunnableWithMessageHistory(
    executor,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

# Conversación con memoria
config = {"configurable": {"session_id": "usuario-123"}}

agent_con_memoria.invoke({"input": "Me llamo Sebastián"}, config=config)
agent_con_memoria.invoke({"input": "¿Cómo me llamo?"}, config=config)
# → "Te llamas Sebastián"
```

---

## 🔄 Ciclo del Agent

```mermaid
graph TD
    A[Input del usuario] --> B{Agent piensa}
    B -->|necesita info| C[Llama un Tool]
    C --> D[Observa resultado]
    D --> B
    B -->|tiene suficiente info| E[Genera respuesta final]
```

---

## ⚠️ Configuración Importante

| Parámetro | Qué hace | Recomendación |
|-----------|----------|---------------|
| `verbose` | Muestra el razonamiento | `True` para debug |
| `max_iterations` | Límite de pasos | 5-10 para evitar loops |
| `handle_parsing_errors` | Auto-corrige | `True` en producción |
| `return_intermediate_steps` | Devuelve pasos intermedios | `True` para logging |

```python
executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=10,
    handle_parsing_errors=True
)
```

---

## 📋 Agents vs Chains — ¿Cuándo Usar Cada Uno?

| Usa Chain cuando... | Usa Agent cuando... |
|---------------------|---------------------|
| El flujo es predecible | No sabes qué pasos se necesitan |
| Quieres control total | Quieres que el LLM decida |
| Rapidez es prioridad | Flexibilidad es prioridad |
| Poca variación en inputs | Gran variación en inputs |

---

**← Anterior:** [07 - RAG con Supabase](07-rag.md)  
**Siguiente →** [09 - Casos Reales](09-casos-reales.md)
