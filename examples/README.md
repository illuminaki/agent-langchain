# Examples

Ejemplos ejecutables de LangChain — desde un chain mínimo hasta un chat interactivo con RAG, Tools y Output Parsers.

---

## Ejecucion ordenada — que archivo ejecutar y cuando

Hay tres archivos ejecutables. Este es el orden correcto:

| Orden | Archivo | Cuando ejecutarlo |
|-------|---------|------------------|
| 1 | `examples/ingest.py` | **Primera vez** y cada vez que agregues o cambies documentos en `data/` |
| 2 | `examples/langchain_demo.py` | **Cada vez** que quieras usar el chat interactivo |
| - | `examples/mission_chain.py` | Opcional — chain simple por CLI, no necesita ingest |

### Primera vez (setup completo)

Todos los comandos desde la **raiz del repo** con el **venv activo**:

```bash
# 1. Activar el entorno virtual
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# 2. Instalar dependencias (solo la primera vez)
pip install langchain langchain-openai langchain-community \
            langchain-text-splitters langchain-chroma chromadb python-dotenv

# 3. Crear .env en la raiz con tu API key (solo la primera vez)
# OPENAI_API_KEY=sk-tu-api-key

# 4. Generar el indice ChromaDB para el modo rag (solo la primera vez)
python3 examples/ingest.py

# 5. Verificar que el indice se creo correctamente
python3 examples/ingest.py --info

# 6. Abrir el demo interactivo
python3 examples/langchain_demo.py
```

### Sesiones siguientes (uso normal)

```bash
source venv/bin/activate
python3 examples/langchain_demo.py
```

### Cuando agregar nueva informacion al RAG

```bash
# 1. Coloca tu nuevo .txt en examples/data/
cp mi_nuevo_doc.txt examples/data/

# 2. Re-indexar (solo agrega lo nuevo, no toca lo ya indexado)
python3 examples/ingest.py

# 3. Verificar
python3 examples/ingest.py --info

# 4. Abrir el demo y usar /modo rag
python3 examples/langchain_demo.py
```

> Si **modificaste** un archivo ya indexado (no solo agregaste uno nuevo), usa `--reset` para reconstruir el indice desde cero:
> ```bash
> python3 examples/ingest.py --reset
> ```

---

## langchain_demo.py — Chat Interactivo en Terminal

El ejemplo principal. Cubre **4 modos** que puedes cambiar en tiempo real:

| Modo | Que practica | Requiere |
|------|-------------|----------|
| `chat` | Chain basico + memoria de conversacion | Solo API key |
| `rag` | RAG con ChromaDB — busca en docs indexados | `ingest.py` ejecutado |
| `parser` | PydanticOutputParser — respuestas estructuradas | Solo API key |
| `tools` | Agent con Tools — el LLM decide que funcion usar | Solo API key |

### Base de datos vectorial

| Entorno | DB Vectorial | Detalles |
|---------|-------------|----------|
| **Demo (local)** | **ChromaDB** | Persistente en disco, sin servidor, carpeta `data/chroma_db/` |
| **Produccion** | **Supabase pgvector** | PostgreSQL + extension vector — ver `docs/07-rag.md` |

### Comandos disponibles dentro del chat

```
/help              — muestra ayuda
/modo chat         — Chat con memoria
/modo rag          — RAG con ChromaDB (busca en el indice persistente)
/modo parser       — Output parser Pydantic (escribe un concepto de LangChain)
/modo tools        — Agent que usa tools dinámicamente
/historia          — muestra el historial del chat
/limpiar           — reinicia el historial
/salir             — termina la sesión
```

### Ejemplos de uso por modo

**Modo chat** (memoria de conversación):
```
[chat] Tu: ¿qué es LCEL?
[chat] Tu: ¿y cómo se diferencia de un agent?
[chat] Tu: dame un ejemplo de código
```

**Modo rag** (busca en el indice ChromaDB generado por `ingest.py`):
```
[rag] Tu: ¿qué chunk_size recomiendas para RAG?
[rag] Tu: ¿cuándo usar ChromaDB y cuándo Supabase?
[rag] Tu: ¿qué variables de entorno necesito?
```

> Nota: el modo `rag` requiere que el indice exista. Si ves un error, ejecuta primero `python3 examples/ingest.py`.

**Modo parser** (escribe un concepto, recibes JSON validado):
```
[parser] Tu: retriever
[parser] Tu: embeddings
[parser] Tu: AgentExecutor
```

**Modo tools** (el LLM decide qué tool usar):
```
[tools] Tu: ¿qué es un retriever?
[tools] Tu: compara Chain vs Agent
[tools] Tu: cuánto es 1536 * 0.0001
```

---

## ingest.py — Indexador de documentos para RAG

Indexa todos los `.txt` de `examples/data/` en ChromaDB. El flujo completo de ejecucion esta documentado al inicio de este archivo.

| Comando | Cuando usarlo |
|---------|---------------|
| `python3 examples/ingest.py` | Primera vez, o cuando agregas un `.txt` nuevo |
| `python3 examples/ingest.py --info` | Ver cuantos chunks hay y de que archivos |
| `python3 examples/ingest.py --reset` | Cuando modificas un `.txt` ya indexado, o cambias `chunk_size` |

---

## mission_chain.py — Componente base (CLI)

Convierte una misión en un plan accionable con LangChain.

```bash
python3 examples/mission_chain.py \
  --mission "Crear un asistente de soporte para e-commerce" \
  --context "Tenemos FAQs y políticas de devolución" \
  --constraints "MVP en 2 semanas"
```

---

## Estructura

```
examples/
├── langchain_demo.py      ← Demo interactivo principal (4 modos)
├── ingest.py              ← Indexador de documentos para RAG
├── mission_chain.py       ← Chain simple con CLI
├── data/
│   ├── langchain_docs.txt ← Documento base (incluido en el repo)
│   ├── *.txt              ← Agrega aqui tus propios documentos
│   └── chroma_db/         ← Indice ChromaDB (generado, NO subir a git)
└── README.md              ← Este archivo
```
