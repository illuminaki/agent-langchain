# 02 — ¿Qué es LangChain?

> **Objetivo:** Entender qué es LangChain, por qué existe y cómo encajan sus piezas.

---

## 🧩 Definición Simple

**LangChain** es un framework de Python/JS que te permite construir aplicaciones con LLMs de forma modular.

> Piensa en LangChain como **LEGO para LLMs** — cada pieza hace una cosa, y tú las conectas como quieras.

---

## 🏗️ El Ecosistema LangChain

```mermaid
graph TB
    subgraph "🧱 LangChain Core"
        A[Prompts] --> B[Models]
        B --> C[Output Parsers]
        A --> D[Chains]
        D --> E[Agents]
    end
    
    subgraph "📦 Integraciones"
        F[OpenAI]
        G[Supabase]
        H[APIs Externas]
    end
    
    subgraph "🔧 Herramientas"
        I[LangSmith - Debug]
        J[LangServe - Deploy]
        K[LangGraph - Workflows]
    end
    
    B --> F
    D --> G
    E --> H
```

---

## 🔑 Conceptos Clave

### 1. Models (Modelos)
La conexión al LLM. LangChain soporta múltiples proveedores.

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
respuesta = llm.invoke("Hola mundo")
```

### 2. Prompts (Plantillas)
Templates reutilizables para estructurar tus instrucciones.

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "Eres un experto en {tema}"),
    ("human", "{pregunta}")
])
```

### 3. Chains (Cadenas)
La conexión entre componentes: `Prompt → Model → Output`.

```python
chain = prompt | llm  # Así de simple con LCEL
```

### 4. Output Parsers
Convierten texto libre en datos estructurados (JSON, objetos, listas).

### 5. Agents
LLMs que **deciden qué herramientas usar** para resolver un problema.

### 6. RAG (Retrieval-Augmented Generation)
Patrón para darle **contexto real** al modelo desde tus propios datos.

---

## 🔗 LCEL — LangChain Expression Language

La forma moderna de componer componentes en LangChain usa el operador pipe `|`:

```python
# Estilo LCEL (recomendado)
chain = prompt | llm | output_parser

# Equivalente a:
# 1. Formatear el prompt
# 2. Enviar al LLM
# 3. Parsear la respuesta
```

**¿Por qué LCEL?**
- ✅ Sintaxis limpia y legible
- ✅ Streaming automático
- ✅ Ejecución en paralelo
- ✅ Reintentos y fallbacks

---

## 📦 Paquetes Principales

| Paquete | Para qué sirve |
|---------|----------------|
| `langchain-core` | Abstracciones base (prompts, parsers) |
| `langchain-openai` | Integración con OpenAI |
| `langchain-community` | Integraciones de la comunidad |
| `langchain` | Framework completo |
| `langgraph` | Workflows y agentes avanzados |

---

## 🆚 ¿Por qué LangChain y no directo a la API?

| Aspecto | API Directa | LangChain |
|---------|------------|-----------|
| Prompts dinámicos | Manual | Templates reutilizables |
| Cambiar modelo | Reescribir código | Cambiar 1 línea |
| Respuestas estructuradas | Parsear JSON a mano | Output Parsers |
| Memoria | Implementar tú mismo | Built-in |
| RAG | Construir pipeline completo | Componentes listos |
| Debug | `print()` | LangSmith |

---

## 💡 Conclusión

LangChain te da **piezas modulares** para resolver cada problema de los LLMs que vimos en el módulo anterior. En el siguiente módulo, vamos a construir tu primera chain.

---

**← Anterior:** [01 - Problemas de los LLMs](01-problemas-llms.md)  
**Siguiente →** [03 - Primer Chain](03-primer-chain.md)
