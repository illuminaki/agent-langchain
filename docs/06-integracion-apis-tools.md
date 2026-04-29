# 06 — Integración con APIs y Tools

> **Objetivo:** Aprender a darle al LLM la capacidad de ejecutar funciones y consultar APIs externas.

---

## 🎯 ¿Qué es un Tool?

Un **Tool** es una función Python que el LLM puede **decidir usar** para obtener información o ejecutar acciones.

```mermaid
graph LR
    A[LLM] -->|decide llamar| B[🔧 Tool: buscar_clima]
    B -->|resultado| A
    A -->|respuesta final| C[Usuario]
```

> 💡 Los Tools son el puente entre el LLM y el **mundo real** — resuelven el problema de desactualización y falta de acción.

---

## 🚀 Ejemplo 1: Crear un Tool Simple

```python
from langchain_core.tools import tool

@tool
def calcular_precio(precio: float, descuento: float) -> str:
    """Calcula el precio final aplicando un porcentaje de descuento.
    
    Args:
        precio: Precio original del producto
        descuento: Porcentaje de descuento (ej: 20 para 20%)
    """
    final = precio * (1 - descuento / 100)
    return f"Precio final: ${final:.2f} (descuento del {descuento}%)"

# Probar el tool directamente
print(calcular_precio.invoke({"precio": 100, "descuento": 15}))
# → "Precio final: $85.00 (descuento del 15%)"
```

> ⚠️ **El docstring es CRUCIAL** — es lo que el LLM lee para decidir cuándo usar el tool.

---

## 🚀 Ejemplo 2: Tool que Llama a una API

```python
import requests

@tool
def obtener_precio_crypto(moneda: str) -> str:
    """Obtiene el precio actual en USD de una criptomoneda.
    
    Args:
        moneda: Nombre de la criptomoneda (bitcoin, ethereum, etc.)
    """
    url = f"https://api.coingecko.com/api/v3/simple/price?ids={moneda}&vs_currencies=usd"
    response = requests.get(url)
    data = response.json()
    
    if moneda in data:
        precio = data[moneda]["usd"]
        return f"El precio de {moneda} es ${precio:,.2f} USD"
    return f"No se encontró la moneda: {moneda}"
```

---

## 🔗 Bind Tools al LLM

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")

# Conectar tools al modelo
llm_con_tools = llm.bind_tools([calcular_precio, obtener_precio_crypto])

# El LLM ahora puede decidir qué tool usar
respuesta = llm_con_tools.invoke("¿Cuánto cuesta bitcoin ahora?")
print(respuesta.tool_calls)
# [{'name': 'obtener_precio_crypto', 'args': {'moneda': 'bitcoin'}}]
```

---

## 🚀 Ejemplo 3: Ciclo Completo — Tool Calling

```python
from langchain_core.messages import HumanMessage, ToolMessage

# 1. El usuario pregunta
messages = [HumanMessage(content="¿Cuánto cuesta bitcoin?")]

# 2. El LLM decide llamar un tool
respuesta = llm_con_tools.invoke(messages)
messages.append(respuesta)

# 3. Ejecutar el tool con los argumentos que el LLM decidió
for tool_call in respuesta.tool_calls:
    if tool_call["name"] == "obtener_precio_crypto":
        resultado = obtener_precio_crypto.invoke(tool_call["args"])
        messages.append(ToolMessage(
            content=resultado,
            tool_call_id=tool_call["id"]
        ))

# 4. El LLM genera la respuesta final con el resultado del tool
respuesta_final = llm_con_tools.invoke(messages)
print(respuesta_final.content)
# → "El precio actual de Bitcoin es $67,234.50 USD"
```

---

## 🧰 Tool con Supabase

```python
from supabase import create_client

supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])

@tool
def buscar_usuario(email: str) -> str:
    """Busca un usuario en la base de datos por su email.
    
    Args:
        email: Email del usuario a buscar
    """
    resultado = supabase.table("usuarios").select("*").eq("email", email).execute()
    
    if resultado.data:
        user = resultado.data[0]
        return f"Usuario: {user['nombre']} - Plan: {user['plan']}"
    return "Usuario no encontrado"
```

---

## 🔀 Flujo de Tool Calling

```mermaid
sequenceDiagram
    participant U as Usuario
    participant L as LLM
    participant T as Tool
    
    U->>L: "¿Cuánto cuesta bitcoin?"
    L->>L: Analiza → necesito obtener_precio_crypto
    L->>T: obtener_precio_crypto("bitcoin")
    T->>L: "$67,234.50 USD"
    L->>U: "Bitcoin cuesta $67,234.50 USD actualmente"
```

---

## 📋 Buenas Prácticas para Tools

| Práctica | Por qué |
|----------|---------|
| Docstrings descriptivos | El LLM los usa para decidir |
| Nombres claros | `buscar_usuario` > `fn1` |
| Tipos en los parámetros | Ayuda al LLM a enviar datos correctos |
| Manejo de errores | Retorna mensajes claros, no excepciones |
| Retorno como string | El LLM procesa texto mejor |

---

**← Anterior:** [05 - Output Parsers](05-output-parsers.md)  
**Siguiente →** [07 - RAG con Supabase](07-rag.md)
