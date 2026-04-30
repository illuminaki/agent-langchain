# LangChain para Principiantes — De Cero a Agente

> Guía práctica para devs que quieren entender y construir aplicaciones con LLMs usando **LangChain** (Python) y **Supabase**.

---

## ¿Para quién es este repo?

Para desarrolladores que:
- Saben programar pero **nunca han trabajado con LLMs**
- Quieren entender **por qué** se necesita un framework como LangChain
- Buscan construir cosas reales: chatbots, RAG, agentes autónomos
- Quieren usar **Supabase** como vector store en producción

---

## Roadmap de Aprendizaje

| # | Módulo | Descripción | Duración |
|---|--------|-------------|----------|
| 01 | [Problemas de los LLMs](docs/01-problemas-llms.md) | Por qué no basta con llamar a la API | ~15 min |
| 02 | [¿Qué es LangChain?](docs/02-que-es-langchain.md) | El framework y su ecosistema | ~15 min |
| 03 | [Primer Chain](docs/03-primer-chain.md) | Tu primera cadena funcional | ~20 min |
| 04 | [Composición de Chains](docs/04-composicion-chains.md) | Encadenar operaciones complejas | ~20 min |
| 05 | [Output Parsers](docs/05-output-parsers.md) | Estructurar la respuesta del LLM | ~25 min |
| 06 | [Tools & APIs](docs/06-integracion-apis-tools.md) | Conectar el LLM al mundo real | ~25 min |
| 07 | [RAG con Supabase](docs/07-rag.md) | Retrieval-Augmented Generation | ~30 min |
| 08 | [Agents](docs/08-agents.md) | LLMs que toman decisiones | ~25 min |
| 09 | [Casos Reales](docs/09-casos-reales.md) | Chatbot, asistente, automatización | ~20 min |

---

## Setup Rápido

### Requisitos Previos
- Python 3.10+
- Una API key de OpenAI (o modelo compatible)
- Cuenta en [Supabase](https://supabase.com) (gratis)

### Instalación

```bash
# Clonar el repo
git clone https://github.com/illuminaki/agent-langchain.git
cd agent-langchain

# Crear y activar entorno virtual (recomendado)
python3 -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# Instalar dependencias del demo interactivo
pip install langchain langchain-openai langchain-community \
            langchain-text-splitters langchain-chroma chromadb python-dotenv

# Dependencias opcionales (solo si usas Supabase en produccion)
# pip install supabase
```

### Variables de Entorno

Crea un archivo `.env` en la raíz (nunca lo subas a git — ya está en `.gitignore`):

```env
OPENAI_API_KEY=sk-tu-api-key

# Solo si usas RAG con Supabase en produccion (opcional para el demo)
SUPABASE_URL=https://tu-proyecto.supabase.co
SUPABASE_KEY=tu-anon-key
```

### Base de Datos Vectorial

| Entorno | DB Vectorial | Notas |
|---------|-------------|-------|
| **Desarrollo** | **ChromaDB** (local) | Persistente en disco, sin servidor — usado en `langchain_demo.py` |
| **Produccion** | **Supabase pgvector** | PostgreSQL con extension vector — ver modulo 07 |

---

## Estructura del Repo

```
agent-langchain/
├── .env                   ← Variables de entorno (NO subir a git)
├── .gitignore             ← Protege .env y venv/
├── README.md              ← Estás aquí
├── docs/                  ← Guías de aprendizaje (01 al 09)
├── examples/
│   ├── langchain_demo.py  ← Demo interactivo principal (4 modos)
│   ├── mission_chain.py   ← Chain simple con CLI
│   └── data/
│       ├── langchain_docs.txt  ← Documento base para RAG
│       └── chroma_db/          ← Indice ChromaDB (generado, NO subir a git)
└── venv/                  ← Entorno virtual Python (NO subir a git)
```

---

## Ejecucion paso a paso

Sigue este orden exacto la **primera vez**. Todos los comandos se ejecutan desde la raiz del repo.

### Paso 1 — Preparar el entorno (una sola vez)

```bash
# Crear entorno virtual
python3 -m venv venv

# Activar el entorno virtual
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# Instalar dependencias
pip install langchain langchain-openai langchain-community \
            langchain-text-splitters langchain-chroma chromadb python-dotenv
```

### Paso 2 — Configurar credenciales (una sola vez)

Crea el archivo `.env` en la raiz del repo:

```env
OPENAI_API_KEY=sk-tu-api-key
```

### Paso 3 — Indexar documentos para RAG (una sola vez, o cuando agregues nuevos docs)

```bash
# Archivo: examples/ingest.py
# Genera el indice ChromaDB que usa el modo rag del demo
python3 examples/ingest.py

# Verificar que se indexo correctamente
python3 examples/ingest.py --info
```

> Este paso es obligatorio antes de usar el modo `rag`. Solo necesitas repetirlo cuando agregues o modifiques archivos en `examples/data/`.

### Paso 4 — Ejecutar el demo interactivo

```bash
# Archivo: examples/langchain_demo.py
# Chat en terminal con 4 modos: chat, rag, parser, tools
python3 examples/langchain_demo.py
```

Dentro del demo cambia de modo con `/modo <nombre>`:

```
/modo chat    # Chain + memoria de conversacion
/modo rag     # RAG con ChromaDB (requiere haber ejecutado ingest.py)
/modo parser  # PydanticOutputParser — escribe un concepto de LangChain
/modo tools   # Agent que decide que tool usar
/salir        # Terminar
```

### (Opcional) Chain simple por CLI

```bash
# Archivo: examples/mission_chain.py
# Convierte una mision en un plan accionable
python3 examples/mission_chain.py \
  --mission "Crear un asistente de soporte para e-commerce" \
  --context "Tenemos FAQs y politicas de devolucion" \
  --constraints "MVP en 2 semanas"
```

---

### Referencia rapida — que ejecutar y cuando

| Cuando | Archivo a ejecutar |
|--------|-------------------|
| Primera vez o entorno nuevo | `pip install ...` + `ingest.py` + `langchain_demo.py` |
| Cada vez que quieras usar el demo | `langchain_demo.py` |
| Agregaste un `.txt` nuevo a `data/` | `ingest.py` |
| Modificaste un `.txt` ya indexado | `ingest.py --reset` |
| Solo probar el chain basico | `mission_chain.py` |

Documentacion detallada en `examples/README.md`.

---

## ¿Cómo usar este repo?

1. **Lee en orden** — cada módulo construye sobre el anterior
2. **Copia y ejecuta** — cada guía tiene código funcional
3. **Experimenta** — cambia prompts, modelos, fuentes de datos
4. **Comparte** — PRs y issues son bienvenidos

---

## Contribuir

¿Encontraste un error o quieres agregar un ejemplo? Abre un **issue** o envía un **PR**.

---

## Licencia

MIT — Usa, modifica y comparte libremente.
