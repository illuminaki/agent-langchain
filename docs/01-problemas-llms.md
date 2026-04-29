# 01 — Problemas de los LLMs

> **Objetivo:** Entender por qué NO basta con hacer `openai.chat.completions.create()` y listo.

---

## 🤔 ¿Por qué necesitamos más que una API?

Los LLMs son increíblemente poderosos, pero tienen **limitaciones reales** que necesitas conocer antes de construir productos con ellos.

---

## 🚨 Los 5 Problemas Fundamentales

### 1. Alucinaciones
El modelo **inventa información** con total confianza.

```
👤 "¿Cuál es el teléfono de soporte de mi empresa?"
🤖 "El teléfono de soporte es +1-800-555-0123"  ← INVENTADO
```

**¿Por qué pasa?** El LLM genera texto estadísticamente probable, no verdadero. No tiene acceso a tus datos reales.

**Solución:** RAG (Módulo 07) — dale contexto real al modelo.

---

### 2. Ventana de Contexto Limitada
El modelo solo puede "ver" una cantidad limitada de texto a la vez.

| Modelo | Contexto Máximo |
|--------|----------------|
| GPT-3.5 | ~16K tokens |
| GPT-4o | ~128K tokens |
| Claude 3.5 | ~200K tokens |

> 💡 **1 token ≈ 0.75 palabras en inglés**, menos en español.

**Problema real:** Si tu documento tiene 500 páginas, no cabe en una sola llamada.

**Solución:** Chunking + Embeddings (Módulo 07).

---

### 3. Sin Memoria de Conversación
Cada llamada a la API es **independiente**. El modelo no recuerda lo que dijiste antes.

```python
# Llamada 1
respuesta = llm.invoke("Me llamo Sebastián")
# → "¡Hola Sebastián!"

# Llamada 2
respuesta = llm.invoke("¿Cómo me llamo?")
# → "No tengo esa información" 😱
```

**Solución:** Memory en LangChain (Módulos 03 y 08).

---

### 4. Desactualización
El modelo fue entrenado hasta una fecha específica. **No sabe qué pasó después**.

```
👤 "¿Cuánto vale el dólar hoy?"
🤖 "Según mis datos de entrenamiento..." ← DESACTUALIZADO
```

**Solución:** Tools y APIs externas (Módulo 06).

---

### 5. No Puede Ejecutar Acciones
El modelo solo genera texto. **No puede** enviar emails, consultar bases de datos, ni llamar APIs por sí solo.

**Solución:** Agents con Tools (Módulos 06 y 08).

---

## 🔑 Resumen Visual

```mermaid
graph TD
    A[LLM Crudo] --> B[❌ Alucina]
    A --> C[❌ Contexto limitado]
    A --> D[❌ Sin memoria]
    A --> E[❌ Desactualizado]
    A --> F[❌ No ejecuta acciones]
    
    B --> G[✅ RAG]
    C --> H[✅ Chunking + Embeddings]
    D --> I[✅ Memory]
    E --> J[✅ Tools + APIs]
    F --> K[✅ Agents]
    
    G --> L[🧠 LangChain]
    H --> L
    I --> L
    J --> L
    K --> L
```

---

## 💡 Conclusión

**LangChain existe porque los LLMs solos no son suficientes.** Necesitas un framework que agregue:
- Contexto real (RAG)
- Memoria de conversación
- Conexión a APIs y herramientas
- Estructura en las respuestas

---

**Siguiente →** [02 - ¿Qué es LangChain?](02-que-es-langchain.md)
