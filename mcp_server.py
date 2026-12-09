"""StudyBot MCP: read-only cross-course retrieval."""
import os
from fastmcp import FastMCP
from langchain_ollama import OllamaEmbeddings
from faiss_io import load_index
import bot_config as C

mcp = FastMCP("studybot")

@mcp.tool
def find_concept_locations(concept: str) -> dict:
    """전공 개념의 관련 강의자료 후보를 학년·과목별로 찾아 원문 일부와 출처를 반환한다."""
    if not concept.strip():
        return {"hits": []}
    store = load_index(C.INDEX_DIR, OllamaEmbeddings(model=os.getenv("EMBED_MODEL", "qwen3-embedding:4b-q4_K_M")))
    if store is None:
        raise RuntimeError("먼저 build_my_index.py를 실행하세요.")
    hits, seen = [], set()
    for doc, distance in store.similarity_search_with_score(concept, k=40):
        m = doc.metadata
        key = (m.get("year"), m.get("semester"), m.get("subject") or m.get("source"))
        if key in seen:
            continue
        seen.add(key)
        hits.append({"source": C.source_label(doc), "excerpt": doc.page_content[:350],
                     "distance": float(distance)})
        if len(hits) == 6:
            break
    return {"hits": hits}

if __name__ == "__main__":
    mcp.run(show_banner=False)
