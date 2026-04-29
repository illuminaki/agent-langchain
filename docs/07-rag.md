# 07 — RAG con Supabase

> **Objetivo:** Implementar Retrieval-Augmented Generation (RAG) usando Supabase como vector store para darle al LLM acceso a tus datos reales.

---

## 🎯 ¿Qué es RAG?

**RAG** (Retrieval-Augmented Generation) es un patrón que resuelve el problema de las alucinaciones dandole al LLM **contexto real** antes de que responda.

```mermaid
graph LR
    A[📄 Tus Documentos] --> B[✂️ Chunks]
    B --> C[🧮 Embeddings]
    C --> D[(🗄️ Supabase pgvector)]
    
    E[❓ Pregunta del usuario] --> F[🧮 Embedding de la pregunta]
    F --> D
    D -->|documentos similares| G[📝 Prompt + Contexto]
    G --> H[🤖 LLM]
    H --> I[✅ Respuesta fundamentada]
```

---

## 🏗️ Setup: Supabase con pgvector

### Paso 1: Activar pgvector en Supabase

Ve a tu proyecto en Supabase → **Database** → **Extensions** → busca `vector` → activar.

### Paso 2: Crear la Tabla de Documentos

Ejecuta este SQL en el **SQL Editor** de Supabase:

```sql
-- Activar la extensión
create extension if not exists vector;

-- Crear tabla para documentos
create table documents (
  id bigserial primary key,
  content text,
  metadata jsonb,
  embedding vector(1536)  -- OpenAI embeddings tienen 1536 dimensiones
);

-- Crear función de búsqueda por similaridad
create or replace function match_documents (
  query_embedding vector(1536),
  match_count int default 5,
  filter jsonb default '{}'
)
returns table (
  id bigint,
  content text,
  metadata jsonb,
  similarity float
)
language plpgsql
as $$
begin
  return query
  select
    documents.id,
    documents.content,
    documents.metadata,
    1 - (documents.embedding <=> query_embedding) as similarity
  from documents
  where documents.metadata @> filter
  order by documents.embedding <=> query_embedding
  limit match_count;
end;
$$;
```

---

## 📦 Instalar Dependencias

```bash
pip install langchain langchain-openai langchain-community supabase vecs
```

---

## 🚀 Pipeline RAG Completo

### Paso 1: Cargar Documentos

```python
from langchain_community.document_loaders import TextLoader, PyPDFLoader

# Cargar un archivo de texto
loader = TextLoader("mi_documento.txt")
docs = loader.load()

# O cargar un PDF
# loader = PyPDFLoader("manual.pdf")
# docs = loader.load()

print(f"Documentos cargados: {len(docs)}")
```

### Paso 2: Dividir en Chunks

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,       # Tamaño máximo de cada chunk
    chunk_overlap=50,     # Solapamiento entre chunks
    separators=["\n\n", "\n", ". ", " "]
)

chunks = splitter.split_documents(docs)
print(f"Chunks generados: {len(chunks)}")
```

> 💡 **¿Por qué chunks?** Un documento de 100 páginas no cabe en la ventana de contexto. Los chunks permiten buscar solo las partes relevantes.

### Paso 3: Crear Embeddings y Guardar en Supabase

```python
import os
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import SupabaseVectorStore
from supabase import create_client

# Conectar a Supabase
supabase = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_KEY"]
)

# Crear embeddings con OpenAI
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# Guardar en Supabase
vector_store = SupabaseVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    client=supabase,
    table_name="documents",
    query_name="match_documents"
)

print("✅ Documentos guardados en Supabase con embeddings")
```

### Paso 4: Buscar Documentos Similares

```python
# Búsqueda por similaridad
resultados = vector_store.similarity_search(
    "¿Cuál es la política de devoluciones?",
    k=3  # Top 3 resultados
)

for doc in resultados:
    print(f"📄 {doc.page_content[:100]}...")
```

### Paso 5: Chain RAG Completo

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Crear retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# Prompt con contexto
prompt = ChatPromptTemplate.from_template("""
Responde la pregunta basándote ÚNICAMENTE en el siguiente contexto.
Si no encuentras la respuesta en el contexto, di "No tengo información sobre eso".

Contexto:
{contexto}

Pregunta: {pregunta}

Respuesta:
""")

# Función helper para formatear documentos
def formatear_docs(docs):
    return "\n\n---\n\n".join(doc.page_content for doc in docs)

# Chain RAG
rag_chain = (
    {
        "contexto": retriever | formatear_docs,
        "pregunta": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# ¡Usar!
respuesta = rag_chain.invoke("¿Cuál es la política de devoluciones?")
print(respuesta)
```

---

## 🔀 Flujo Completo Visualizado

```mermaid
sequenceDiagram
    participant U as Usuario
    participant R as Retriever
    participant S as Supabase
    participant L as LLM
    
    U->>R: "¿Política de devoluciones?"
    R->>S: Embedding de la pregunta → búsqueda vectorial
    S->>R: Top 3 chunks similares
    R->>L: Prompt + Contexto (chunks) + Pregunta
    L->>U: "Según nuestra política, tienes 30 días..."
```

---

## ⚙️ Parámetros Importantes

| Parámetro | Qué hace | Recomendación |
|-----------|----------|---------------|
| `chunk_size` | Tamaño de cada fragmento | 300-1000 caracteres |
| `chunk_overlap` | Solapamiento entre chunks | 10-20% del chunk_size |
| `k` | Cantidad de resultados | 3-5 para preguntas, más para resúmenes |
| `model` (embeddings) | Modelo de embedding | `text-embedding-3-small` (económico) |

---

## 🛡️ Tips para RAG en Producción

1. **Pre-procesa bien** — Limpia tus documentos antes de hacer chunking
2. **Metadata es clave** — Agrega `source`, `page`, `category` a cada chunk
3. **Filtra por metadata** — Busca solo en documentos relevantes
4. **Evalúa calidad** — No todo documento aporta valor
5. **Monitorea costos** — Cada embedding cuesta dinero (poco, pero suma)

---

## 🆚 ¿Por qué Supabase para RAG?

| Ventaja | Detalle |
|---------|---------|
| pgvector built-in | No necesitas un servicio aparte |
| SQL + Vectores | Combina búsqueda semántica con filtros SQL |
| Gratis para empezar | Plan free generoso |
| Auth integrado | Seguridad lista para producción |
| Realtime | Puedes escuchar cambios en los docs |

---

**← Anterior:** [06 - Integración con APIs](06-integracion-apis-tools.md)  
**Siguiente →** [08 - Agents](08-agents.md)
