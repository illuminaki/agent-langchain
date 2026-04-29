# 04 — Composición de Chains

> **Objetivo:** Aprender a conectar múltiples chains para resolver problemas complejos paso a paso.

---

## 🧩 ¿Por Qué Componer Chains?

Un solo chain hace una tarea. Pero los problemas reales requieren **múltiples pasos**:

```mermaid
graph LR
    A[Analizar texto] --> B[Extraer datos] --> C[Generar reporte]
```

> 💡 En lugar de meter todo en un solo prompt gigante, **divides en pasos** donde cada chain tiene una responsabilidad clara.

---

## 🔗 Composición con LCEL (Pipe)

### Ejemplo 1: Chain Secuencial Simple

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# Chain 1: Generar un chiste
prompt_chiste = ChatPromptTemplate.from_template(
    "Cuenta un chiste corto sobre {tema}"
)

# Chain 2: Explicar por qué es gracioso
prompt_explicar = ChatPromptTemplate.from_template(
    "Explica brevemente por qué este chiste es gracioso:\n\n{chiste}"
)

# Componer
chain_chiste = prompt_chiste | llm | StrOutputParser()
chain_explicar = prompt_explicar | llm | StrOutputParser()

# Ejecución secuencial
chiste = chain_chiste.invoke({"tema": "programadores"})
explicacion = chain_explicar.invoke({"chiste": chiste})

print(f"Chiste: {chiste}")
print(f"\nExplicación: {explicacion}")
```

---

## 🔄 RunnablePassthrough y RunnableLambda

### Ejemplo 2: Pipeline Completo con LCEL

```python
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

# Un chain que resume y luego traduce
prompt_resumen = ChatPromptTemplate.from_template(
    "Resume este texto en 2 líneas:\n\n{texto}"
)

prompt_traducir = ChatPromptTemplate.from_template(
    "Traduce al inglés:\n\n{resumen}"
)

# Pipeline completo con LCEL
chain = (
    {"texto": RunnablePassthrough()}
    | prompt_resumen
    | llm
    | StrOutputParser()
    | (lambda resumen: {"resumen": resumen})
    | prompt_traducir
    | llm
    | StrOutputParser()
)

resultado = chain.invoke("LangChain es un framework para construir apps con LLMs. "
                         "Permite crear chains, agents y sistemas RAG de forma modular.")
print(resultado)
```

---

## 🔀 Chains en Paralelo

### Ejemplo 3: RunnableParallel

```python
from langchain_core.runnables import RunnableParallel

prompt_pros = ChatPromptTemplate.from_template(
    "Lista 3 ventajas de {tecnologia}"
)

prompt_contras = ChatPromptTemplate.from_template(
    "Lista 3 desventajas de {tecnologia}"
)

# Ejecutar ambos chains al mismo tiempo
chain_paralelo = RunnableParallel(
    pros=prompt_pros | llm | StrOutputParser(),
    contras=prompt_contras | llm | StrOutputParser()
)

resultado = chain_paralelo.invoke({"tecnologia": "microservicios"})
print("✅ Pros:", resultado["pros"])
print("❌ Contras:", resultado["contras"])
```

```mermaid
graph TD
    A[Input: microservicios] --> B[Chain Pros]
    A --> C[Chain Contras]
    B --> D[Resultado combinado]
    C --> D
```

---

## 🔁 Patrón: Chain que Alimenta a Otro Chain

### Ejemplo 4: Análisis → Recomendación

```python
prompt_analisis = ChatPromptTemplate.from_template(
    "Analiza este requerimiento de software y lista los componentes necesarios:\n\n{requerimiento}"
)

prompt_recomendacion = ChatPromptTemplate.from_template(
    "Basándote en estos componentes, recomienda un stack tecnológico:\n\n{analisis}"
)

# Chain compuesto
chain = (
    prompt_analisis 
    | llm 
    | StrOutputParser() 
    | (lambda analisis: {"analisis": analisis}) 
    | prompt_recomendacion 
    | llm 
    | StrOutputParser()
)

resultado = chain.invoke({
    "requerimiento": "Necesito una app de e-commerce con pagos, inventario y notificaciones push"
})
print(resultado)
```

---

## 📐 Cuándo Usar Cada Patrón

| Patrón | Cuándo usarlo |
|--------|---------------|
| `chain_a \| chain_b` | Pasos secuenciales dependientes |
| `RunnableParallel` | Tareas independientes que se ejecutan juntas |
| `RunnableLambda` | Transformar datos entre chains |
| `RunnablePassthrough` | Pasar el input sin modificar |

---

## ⚠️ Tips Importantes

1. **Divide y vencerás** — Prompts más pequeños y específicos > un prompt gigante
2. **Nombra tus chains** — Facilita el debugging
3. **Usa `StrOutputParser()`** — Convierte `AIMessage` a `str` entre chains
4. **Prueba cada chain por separado** — Antes de componerlos

---

**← Anterior:** [03 - Primer Chain](03-primer-chain.md)  
**Siguiente →** [05 - Output Parsers](05-output-parsers.md)
