# 🤖 LangChain para Principiantes — De Cero a Agente

> Guía práctica para devs que quieren entender y construir aplicaciones con LLMs usando **LangChain** (Python) y **Supabase**.

---

## 🎯 ¿Para quién es este repo?

Para desarrolladores que:
- Saben programar pero **nunca han trabajado con LLMs**
- Quieren entender **por qué** se necesita un framework como LangChain
- Buscan construir cosas reales: chatbots, RAG, agentes autónomos
- Quieren usar **Supabase** como vector store en producción

---

## 🗺️ Roadmap de Aprendizaje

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

## ⚙️ Setup Rápido

### Requisitos Previos
- Python 3.10+
- Una API key de OpenAI (o modelo compatible)
- Cuenta en [Supabase](https://supabase.com) (gratis)

### Instalación

```bash
# Clonar el repo
git clone https://github.com/illuminaki/agent-langchain.git
cd agent-langchain

# Crear entorno virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Instalar dependencias
pip install langchain langchain-openai langchain-community supabase python-dotenv
```

### Variables de Entorno

Crea un archivo `.env` en la raíz:

```env
OPENAI_API_KEY=sk-tu-api-key
SUPABASE_URL=https://tu-proyecto.supabase.co
SUPABASE_KEY=tu-anon-key
```

---

## 📐 Estructura del Repo

```
agent-langchain/
├── README.md              ← Estás aquí
├── docs/                  ← Guías de aprendizaje (01 al 09)
└── examples/              ← Código de ejemplo (próximamente)
```

---

## 🧠 ¿Cómo usar este repo?

1. **Lee en orden** — cada módulo construye sobre el anterior
2. **Copia y ejecuta** — cada guía tiene código funcional
3. **Experimenta** — cambia prompts, modelos, fuentes de datos
4. **Comparte** — PRs y issues son bienvenidos

---

## 🤝 Contribuir

¿Encontraste un error o quieres agregar un ejemplo? Abre un **issue** o envía un **PR**.

---

## 📄 Licencia

MIT — Usa, modifica y comparte libremente.
