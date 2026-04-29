# 09 — Casos Reales

> **Objetivo:** Ver cómo todo lo aprendido se aplica en 3 proyectos reales que puedes construir hoy.

---

## 🗺️ Mapa de lo Aprendido → Aplicación Real

```mermaid
graph TD
    A[Módulos 01-08] --> B[🤖 Chatbot de Soporte]
    A --> C[📋 Asistente Interno]
    A --> D[⚡ Automatización]
    
    B --> E["Chains + RAG + Memory"]
    C --> F["Agent + Tools + Supabase"]
    D --> G["Agent + APIs + Parsers"]
```

---

## 🤖 Caso 1: Chatbot de Soporte con RAG

**Problema:** Los usuarios hacen las mismas preguntas una y otra vez y el equipo de soporte no da abasto.

**Solución:** Un chatbot que responde desde tu documentación real.

### Arquitectura

```mermaid
graph LR
    A[📄 Docs/FAQs] --> B[Embeddings]
    B --> C[(Supabase)]
    D[Usuario pregunta] --> E[RAG Chain]
    C --> E
    E --> F[Respuesta precisa]
```

### Código Clave

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Vector store con docs de soporte ya cargados
vector_store = SupabaseVectorStore(
    client=supabase,
    embedding=embeddings,
    table_name="documents",
    query_name="match_documents"
)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

prompt = ChatPromptTemplate.from_template("""
Eres un agente de soporte amable y profesional.
Responde SOLO basándote en el contexto proporcionado.
Si no sabes la respuesta, di que vas a escalar el caso a un humano.

Contexto: {contexto}

Cliente: {pregunta}

Agente:
""")

def formatear_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

chatbot_soporte = (
    {"contexto": retriever | formatear_docs, "pregunta": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Uso
respuesta = chatbot_soporte.invoke("¿Cuál es su política de reembolso?")
```

### Módulos que usa
- ✅ RAG (07) — Busca en documentación real
- ✅ Chains (03, 04) — Pipeline de procesamiento
- ✅ Output Parsers (05) — Si necesitas respuestas estructuradas

---

## 📋 Caso 2: Asistente Interno para Empresas

**Problema:** Los empleados pierden tiempo buscando información en múltiples sistemas (Notion, Slack, Drive, DB).

**Solución:** Un agent que consulta todas las fuentes y responde.

### Arquitectura

```mermaid
graph TD
    A[Empleado pregunta] --> B{🤖 Agent}
    B --> C[🔧 Buscar en Supabase]
    B --> D[🔧 Consultar API interna]
    B --> E[🔧 Buscar en docs RAG]
    C --> B
    D --> B
    E --> B
    B --> F[📋 Respuesta consolidada]
```

### Código Clave

```python
from langchain.agents import create_tool_calling_agent, AgentExecutor

@tool
def buscar_empleado(nombre: str) -> str:
    """Busca información de un empleado por nombre."""
    resultado = supabase.table("empleados") \
        .select("nombre, cargo, departamento, email") \
        .ilike("nombre", f"%{nombre}%") \
        .execute()
    
    if resultado.data:
        emp = resultado.data[0]
        return f"{emp['nombre']} - {emp['cargo']} en {emp['departamento']} ({emp['email']})"
    return "Empleado no encontrado"

@tool
def consultar_metricas(departamento: str) -> str:
    """Obtiene métricas de desempeño de un departamento."""
    resultado = supabase.table("metricas") \
        .select("*") \
        .eq("departamento", departamento) \
        .order("fecha", desc=True) \
        .limit(1) \
        .execute()
    
    if resultado.data:
        m = resultado.data[0]
        return f"Métricas de {departamento}: Productividad {m['productividad']}%, Satisfacción {m['satisfaccion']}%"
    return "Sin métricas disponibles"

@tool
def buscar_politicas(tema: str) -> str:
    """Busca en la base de conocimiento de políticas internas."""
    results = vector_store.similarity_search(tema, k=2)
    return "\n".join(doc.page_content for doc in results)

# Agent completo
tools = [buscar_empleado, consultar_metricas, buscar_politicas]

prompt = ChatPromptTemplate.from_messages([
    ("system", """Eres el asistente virtual de la empresa. 
    Ayudas a los empleados a encontrar información rápidamente.
    Sé conciso y profesional."""),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
asistente = AgentExecutor(agent=agent, tools=tools, verbose=True)

# Uso
asistente.invoke({
    "input": "¿Quién es el líder del equipo de desarrollo y cómo van sus métricas?"
})
```

### Módulos que usa
- ✅ Agents (08) — Decide qué consultar
- ✅ Tools (06) — Conecta con Supabase y APIs
- ✅ RAG (07) — Busca en documentos internos

---

## ⚡ Caso 3: Automatización de Procesos

**Problema:** Procesos repetitivos como clasificar tickets, generar reportes, o procesar formularios toman demasiado tiempo.

**Solución:** Un pipeline automatizado con LangChain.

### Arquitectura

```mermaid
graph LR
    A[📥 Nuevo ticket] --> B[🤖 Clasificar]
    B --> C[📊 Prioridad + Categoría]
    C --> D[💾 Guardar en Supabase]
    D --> E[📧 Notificar equipo]
```

### Código Clave

```python
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

# Schema de clasificación
class TicketClasificado(BaseModel):
    categoria: str = Field(description="bug, feature, pregunta, o queja")
    prioridad: str = Field(description="alta, media, o baja")
    resumen: str = Field(description="Resumen en una línea")
    departamento: str = Field(description="Departamento responsable")

parser = PydanticOutputParser(pydantic_object=TicketClasificado)

prompt_clasificar = ChatPromptTemplate.from_template("""
Clasifica este ticket de soporte:

"{ticket}"

{format_instructions}
""")

# Pipeline de automatización
chain_clasificar = prompt_clasificar | llm | parser

def procesar_ticket(texto_ticket: str):
    # 1. Clasificar con LLM
    clasificacion = chain_clasificar.invoke({
        "ticket": texto_ticket,
        "format_instructions": parser.get_format_instructions()
    })
    
    # 2. Guardar en Supabase
    supabase.table("tickets").insert({
        "texto_original": texto_ticket,
        "categoria": clasificacion.categoria,
        "prioridad": clasificacion.prioridad,
        "resumen": clasificacion.resumen,
        "departamento": clasificacion.departamento,
        "estado": "abierto"
    }).execute()
    
    # 3. Retornar resultado
    return clasificacion

# Uso
ticket = "La app se cae cuando intento subir una foto de perfil mayor a 5MB"
resultado = procesar_ticket(ticket)
print(f"📋 {resultado.resumen}")
print(f"🏷️ {resultado.categoria} | ⚡ {resultado.prioridad}")
print(f"🏢 → {resultado.departamento}")
```

**Output:**
```
📋 La aplicación falla al subir fotos de perfil mayores a 5MB
🏷️ bug | ⚡ alta
🏢 → Desarrollo
```

### Módulos que usa
- ✅ Output Parsers (05) — Datos estructurados para la DB
- ✅ Chains (03, 04) — Pipeline de procesamiento
- ✅ Supabase — Persistencia de datos

---

## 📊 Resumen: ¿Qué Módulo Para Qué Caso?

| Caso de Uso | Chains | Parsers | RAG | Tools | Agents |
|-------------|--------|---------|-----|-------|--------|
| Chatbot Soporte | ✅ | ✅ | ✅ | ○ | ○ |
| Asistente Interno | ✅ | ○ | ✅ | ✅ | ✅ |
| Automatización | ✅ | ✅ | ○ | ✅ | ○ |

✅ = Fundamental | ○ = Opcional

---

## 🚀 ¿Qué Sigue?

Ahora que conoces los fundamentos, te recomendamos:

1. **Elegir un caso real** de tu trabajo o proyecto personal
2. **Empezar simple** — un chain con 1-2 tools
3. **Iterar** — agregar RAG, memory, más tools
4. **Evaluar** — usar LangSmith para medir calidad
5. **Desplegar** — LangServe o FastAPI para poner en producción

---

## 📚 Recursos Adicionales

| Recurso | Link |
|---------|------|
| LangChain Docs | [python.langchain.com](https://python.langchain.com) |
| LangSmith | [smith.langchain.com](https://smith.langchain.com) |
| Supabase Docs | [supabase.com/docs](https://supabase.com/docs) |
| OpenAI Cookbook | [cookbook.openai.com](https://cookbook.openai.com) |

---

**← Anterior:** [08 - Agents](08-agents.md)  
**🏠 Inicio:** [README](../README.md)
