from pathlib import Path
from langchain_community.vectorstores import FAISS

def save_index(store, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    store.save_local(str(path))
    return "FAISS local"

def load_index(path, embeddings):
    path = Path(path)
    if not (path / "index.faiss").is_file() or not (path / "index.pkl").is_file():
        return None
    # Only load the index generated locally by build_my_index.py.
    return FAISS.load_local(str(path), embeddings, allow_dangerous_deserialization=True)
