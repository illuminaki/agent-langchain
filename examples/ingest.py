"""
ingest.py — Indexador de documentos para RAG con ChromaDB

Pasos que realiza:
  1. Lee todos los archivos .txt de examples/data/
  2. Los divide en chunks con overlap
  3. Genera embeddings con OpenAI
  4. Guarda (o actualiza) el índice en examples/data/chroma_db/

Uso:
    # Primera vez o cuando agregues archivos nuevos:
    python3 examples/ingest.py

    # Ver cuántos documentos hay en el índice:
    python3 examples/ingest.py --info

    # Reconstruir el índice desde cero (borra y re-indexa todo):
    python3 examples/ingest.py --reset
"""

import argparse
import hashlib
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import os

if not os.environ.get("OPENAI_API_KEY"):
    print("\n[ERROR] No se encontró OPENAI_API_KEY en el entorno.")
    print("  Crea un archivo .env en la raíz del repo con:")
    print("  OPENAI_API_KEY=sk-...\n")
    sys.exit(1)

try:
    from langchain_chroma import Chroma
    from langchain_community.document_loaders import TextLoader
    from langchain_openai import OpenAIEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError as e:
    print(f"\n[ERROR] Faltan dependencias: {e}")
    print("  Instala con:")
    print("    pip install langchain-chroma chromadb langchain-community")
    print("    pip install langchain-openai langchain-text-splitters python-dotenv\n")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
COLLECTION_NAME = "langchain_docs"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
SEPARATORS = ["\n\n", "\n", ". ", " "]

EMBEDDINGS = OpenAIEmbeddings(model="text-embedding-3-small")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _file_hash(path: Path) -> str:
    """MD5 del contenido del archivo — sirve para detectar cambios."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def _cargar_archivos(data_dir: Path) -> list:
    """Carga todos los .txt de data_dir y los divide en chunks."""
    archivos = sorted(data_dir.glob("*.txt"))
    if not archivos:
        print(f"  [AVISO] No hay archivos .txt en {data_dir}")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=SEPARATORS,
    )

    todos_los_chunks = []
    for archivo in archivos:
        print(f"  Cargando: {archivo.name}")
        loader = TextLoader(str(archivo), encoding="utf-8")
        docs = loader.load()

        # Agregar metadata útil a cada documento
        file_hash = _file_hash(archivo)
        for doc in docs:
            doc.metadata["source"] = archivo.name
            doc.metadata["file_hash"] = file_hash

        chunks = splitter.split_documents(docs)
        todos_los_chunks.extend(chunks)
        print(f"    → {len(chunks)} chunks generados")

    return todos_los_chunks


def _get_vector_store() -> Chroma:
    """Devuelve (o crea) el vector store ChromaDB persistente."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=EMBEDDINGS,
        persist_directory=str(CHROMA_DIR),
    )


# ---------------------------------------------------------------------------
# Comandos principales
# ---------------------------------------------------------------------------

def cmd_ingest(reset: bool = False):
    """Indexa documentos nuevos o actualiza los modificados."""

    if reset and CHROMA_DIR.exists():
        import shutil
        shutil.rmtree(CHROMA_DIR)
        print("  Índice existente eliminado (--reset).")

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    chunks = _cargar_archivos(DATA_DIR)

    if not chunks:
        print("\n  No hay documentos para indexar.")
        return

    vector_store = _get_vector_store()

    if reset:
        # Con reset, indexamos todo directo
        print(f"\n  Indexando {len(chunks)} chunks en ChromaDB...")
        vector_store.add_documents(chunks)
    else:
        # Sin reset: solo indexamos chunks de archivos que no estén ya indexados
        # Obtenemos los hashes ya presentes en el índice
        existing = vector_store.get(include=["metadatas"])
        indexed_hashes = {
            m.get("file_hash") for m in existing["metadatas"] if m.get("file_hash")
        }

        nuevos = [c for c in chunks if c.metadata.get("file_hash") not in indexed_hashes]

        if not nuevos:
            print("\n  El índice ya está actualizado — no hay documentos nuevos.")
            return

        print(f"\n  Indexando {len(nuevos)} chunks nuevos (de {len(chunks)} totales)...")
        vector_store.add_documents(nuevos)

    total = vector_store._collection.count()
    print(f"\n  Índice ChromaDB actualizado.")
    print(f"  Ubicacion: {CHROMA_DIR}")
    print(f"  Total de chunks en el índice: {total}")
    print("\n  Ahora puedes usar el modo [rag] en langchain_demo.py")


def cmd_info():
    """Muestra información sobre el índice actual."""
    if not CHROMA_DIR.exists():
        print("\n  El índice no existe. Ejecuta primero:")
        print("    python3 examples/ingest.py\n")
        return

    vector_store = _get_vector_store()
    total = vector_store._collection.count()
    existing = vector_store.get(include=["metadatas"])

    fuentes = {}
    for m in existing["metadatas"]:
        src = m.get("source", "desconocido")
        fuentes[src] = fuentes.get(src, 0) + 1

    print(f"\n  Índice ChromaDB: {CHROMA_DIR}")
    print(f"  Colección:       {COLLECTION_NAME}")
    print(f"  Total chunks:    {total}")
    print(f"\n  Documentos indexados:")
    for fuente, count in sorted(fuentes.items()):
        print(f"    - {fuente}: {count} chunks")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Indexador de documentos para RAG con ChromaDB",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Flujo de trabajo para agregar nueva informacion al RAG:
  1. Agrega un archivo .txt a examples/data/
  2. Ejecuta: python3 examples/ingest.py
  3. Abre el demo:  python3 examples/langchain_demo.py
  4. Cambia a modo rag y consulta el nuevo contenido

Para reconstruir el indice desde cero:
  python3 examples/ingest.py --reset
        """,
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Borra el índice existente y re-indexa todos los documentos desde cero",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Muestra información sobre el índice actual sin modificarlo",
    )

    args = parser.parse_args()

    print("\n  LangChain RAG — Indexador de documentos")
    print("  " + "─" * 40)

    if args.info:
        cmd_info()
    else:
        cmd_ingest(reset=args.reset)


if __name__ == "__main__":
    main()
