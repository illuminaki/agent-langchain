# 03 — Tu Primer Chain

> **Objetivo:** Construir tu primera cadena funcional con LangChain — Prompt → LLM → Respuesta.

---

## 🎯 ¿Qué es un Chain?

Un **chain** es una secuencia de operaciones conectadas:

```mermaid
graph LR
    A[📝 Prompt Template] -->|texto formateado| B[🤖 LLM]
    B -->|respuesta| C[📤 Output]
```

---

## 🛠️ Setup Previo

```python
# Instalar dependencias
# pip install langchain langchain-openai python-dotenv

import os
from dotenv import load_dotenv

load_dotenv()  # Carga OPENAI_API_KEY desde .env
```

---

## 🚀 Ejemplo 1: Chain Mínimo

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# 1. Definir el modelo
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# 2. Crear el prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "Eres un asistente que explica conceptos de programación de forma simple."),
    ("human", "Explícame qué es {concepto} en máximo 3 líneas.")
])

# 3. Crear el chain con LCEL (pipe operator)
chain = prompt | llm

# 4. Ejecutar
respuesta = chain.invoke({"concepto": "una API REST"})
print(respuesta.content)
```

**Output esperado:**
```
Una API REST es una interfaz que permite a diferentes aplicaciones 
comunicarse entre sí a través de HTTP. Usa métodos como GET, POST, 
PUT y DELETE para realizar operaciones sobre recursos identificados por URLs.
```

---

## 🔍 ¿Qué Pasó Internamente?

```mermaid
sequenceDiagram
    participant Tu Código
    participant Prompt
    participant LLM
    
    Tu Código->>Prompt: {"concepto": "una API REST"}
    Prompt->>LLM: "System: Eres un asistente...<br>Human: Explícame qué es una API REST..."
    LLM->>Tu Código: AIMessage(content="Una API REST es...")
```

1. **Prompt** recibe tus variables y genera el texto completo
2. **LLM** recibe el texto y genera la respuesta
3. Recibes un objeto `AIMessage` con la propiedad `.content`

---

## 🚀 Ejemplo 2: Chain con Múltiples Variables

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "Eres un {rol} que habla en {idioma}."),
    ("human", "{pregunta}")
])

chain = prompt | llm

respuesta = chain.invoke({
    "rol": "chef profesional",
    "idioma": "español colombiano",
    "pregunta": "¿Cómo hago un buen café?"
})

print(respuesta.content)
```

---

## 🚀 Ejemplo 3: Chain con Streaming

```python
# Streaming — ver la respuesta token por token
for chunk in chain.stream({"concepto": "machine learning"}):
    print(chunk.content, end="", flush=True)
```

> 💡 El streaming es **gratis** con LCEL — no necesitas código extra.

---

## 🚀 Ejemplo 4: Batch — Múltiples Llamadas

```python
# Procesar varios inputs a la vez
conceptos = [
    {"concepto": "Docker"},
    {"concepto": "Kubernetes"},
    {"concepto": "CI/CD"}
]

respuestas = chain.batch(conceptos)

for r in respuestas:
    print(f"→ {r.content}\n")
```

---

## 📋 Resumen de Métodos

| Método | Uso | Retorno |
|--------|-----|---------|
| `.invoke()` | Una sola llamada | `AIMessage` |
| `.stream()` | Ver tokens en tiempo real | Generador de chunks |
| `.batch()` | Múltiples llamadas en paralelo | Lista de `AIMessage` |
| `.ainvoke()` | Versión async | `AIMessage` (awaitable) |

---

## ⚠️ Errores Comunes

| Error | Causa | Solución |
|-------|-------|----------|
| `KeyError` | Variable faltante en `.invoke()` | Asegúrate de pasar todas las variables del template |
| `AuthenticationError` | API key inválida | Revisa tu `.env` |
| `RateLimitError` | Muchas llamadas | Agrega retry o espera |

---

## 💡 Conclusión

Ya tienes tu primer chain funcionando. La magia de LCEL es que puedes **agregar más componentes** con solo poner otro `|`. Eso es exactamente lo que haremos en el siguiente módulo.

---

**← Anterior:** [02 - ¿Qué es LangChain?](02-que-es-langchain.md)  
**Siguiente →** [04 - Composición de Chains](04-composicion-chains.md)
