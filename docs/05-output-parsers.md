# 05 — Output Parsers

> **Objetivo:** Aprender a forzar al LLM a devolver datos **estructurados** (JSON, objetos, listas) en lugar de texto libre.

---

## 🎯 ¿Por Qué Son Clave?

Sin parsers:
```
🤖 "La capital de Colombia es Bogotá y tiene aproximadamente 7 millones de habitantes..."
```

Con parsers:
```json
{
  "pais": "Colombia",
  "capital": "Bogotá",
  "poblacion": 7000000
}
```

> 💡 **Output parsers son la clave** para integrar respuestas de LLMs con tu código, APIs y bases de datos.

---

## 📦 Parsers Disponibles

| Parser | Output | Cuándo usarlo |
|--------|--------|---------------|
| `StrOutputParser` | `str` | Texto simple entre chains |
| `JsonOutputParser` | `dict` | JSON flexible |
| `PydanticOutputParser` | Objeto tipado | Validación estricta |
| `StructuredOutputParser` | `dict` | Schema definido por campos |
| `CommaSeparatedListOutputParser` | `list[str]` | Listas rápidas |

---

## 🚀 Ejemplo 1: StrOutputParser (Básico)

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

llm = ChatOpenAI(model="gpt-4o-mini")

prompt = ChatPromptTemplate.from_template("Traduce al inglés: {texto}")
chain = prompt | llm | StrOutputParser()

resultado = chain.invoke({"texto": "Hola mundo"})
print(resultado)       # "Hello world"
print(type(resultado)) # <class 'str'>
```

---

## 🚀 Ejemplo 2: JsonOutputParser

```python
from langchain_core.output_parsers import JsonOutputParser

parser = JsonOutputParser()

prompt = ChatPromptTemplate.from_template(
    "Devuelve un JSON con el nombre, país y lenguaje principal de {framework}.\n\n"
    "{format_instructions}"
)

chain = prompt | llm | parser

resultado = chain.invoke({
    "framework": "Django",
    "format_instructions": parser.get_format_instructions()
})

print(resultado)
# {'nombre': 'Django', 'pais': 'Estados Unidos', 'lenguaje': 'Python'}
```

---

## 🚀 Ejemplo 3: PydanticOutputParser (⭐ Recomendado)

El más potente — **valida tipos automáticamente**.

```python
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

# 1. Definir el schema con Pydantic
class Producto(BaseModel):
    nombre: str = Field(description="Nombre del producto")
    precio: float = Field(description="Precio en USD")
    categoria: str = Field(description="Categoría del producto")
    disponible: bool = Field(description="Si está disponible")

# 2. Crear el parser
parser = PydanticOutputParser(pydantic_object=Producto)

# 3. Crear prompt con instrucciones de formato
prompt = ChatPromptTemplate.from_template(
    "Genera información de un producto de tipo {tipo}.\n\n"
    "{format_instructions}"
)

# 4. Chain completo
chain = prompt | llm | parser

resultado = chain.invoke({
    "tipo": "electrónica",
    "format_instructions": parser.get_format_instructions()
})

print(resultado)
# nombre='Auriculares Bluetooth Pro' precio=49.99 categoria='Electrónica' disponible=True
print(resultado.precio)  # 49.99 ← ¡Ya es un float!
```

---

## 🚀 Ejemplo 4: StructuredOutputParser

```python
from langchain.output_parsers import StructuredOutputParser, ResponseSchema

schemas = [
    ResponseSchema(name="resumen", description="Resumen en una línea"),
    ResponseSchema(name="sentimiento", description="positivo, negativo o neutral"),
    ResponseSchema(name="score", description="Puntuación del 1 al 10"),
]

parser = StructuredOutputParser.from_response_schemas(schemas)

prompt = ChatPromptTemplate.from_template(
    "Analiza esta reseña de producto:\n\n{resena}\n\n{format_instructions}"
)

chain = prompt | llm | parser

resultado = chain.invoke({
    "resena": "El producto llegó rápido y funciona perfecto. Muy contento con la compra.",
    "format_instructions": parser.get_format_instructions()
})

print(resultado)
# {'resumen': 'Cliente satisfecho...', 'sentimiento': 'positivo', 'score': '9'}
```

---

## 🚀 Ejemplo 5: Lista Separada por Comas

```python
from langchain_core.output_parsers import CommaSeparatedListOutputParser

parser = CommaSeparatedListOutputParser()

prompt = ChatPromptTemplate.from_template(
    "Lista 5 frameworks de {lenguaje}.\n\n{format_instructions}"
)

chain = prompt | llm | parser

resultado = chain.invoke({
    "lenguaje": "Python",
    "format_instructions": parser.get_format_instructions()
})

print(resultado)
# ['Django', 'Flask', 'FastAPI', 'Pyramid', 'Tornado']
```

---

## 🔀 Flujo Completo con Parser

```mermaid
sequenceDiagram
    participant App
    participant Prompt
    participant LLM
    participant Parser
    
    App->>Prompt: variables + format_instructions
    Prompt->>LLM: prompt formateado con instrucciones de formato
    LLM->>Parser: texto con formato JSON/estructura
    Parser->>App: objeto Python tipado ✅
```

---

## ⚠️ Manejo de Errores

El LLM a veces no respeta el formato. Usa `OutputFixingParser`:

```python
from langchain.output_parsers import OutputFixingParser

# Envuelve tu parser para auto-corregir errores
fixing_parser = OutputFixingParser.from_llm(parser=parser, llm=llm)
```

---

## 📋 ¿Cuál Parser Elegir?

```mermaid
graph TD
    A{¿Qué necesitas?} --> B[Solo texto]
    A --> C[JSON flexible]
    A --> D[Tipos validados]
    A --> E[Lista simple]
    
    B --> F[StrOutputParser]
    C --> G[JsonOutputParser]
    D --> H[PydanticOutputParser ⭐]
    E --> I[CommaSeparatedListOutputParser]
```

---

**← Anterior:** [04 - Composición de Chains](04-composicion-chains.md)  
**Siguiente →** [06 - Integración con APIs y Tools](06-integracion-apis-tools.md)
