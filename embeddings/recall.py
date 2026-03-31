#!/usr/bin/env python3
import argparse
import sys
import json
import os
from pathlib import Path
from typing import List, Tuple, Optional
import logging

import numpy as np

HF_MIRROR_ENV = "HF_ENDPOINT"
DEFAULT_HF_MIRROR = "https://hf-mirror.com"
HF_TRANSFER_ENV = "HF_HUB_ENABLE_HF_TRANSFER"

# Model id for BGE-M3
MODEL_ID = "BAAI/bge-m3"


def setup_hf_mirror(enable_mirror: bool):
    if enable_mirror:
        os.environ.setdefault(HF_MIRROR_ENV, DEFAULT_HF_MIRROR)
        os.environ.setdefault(HF_TRANSFER_ENV, "1")


def _local_dir_for(model_id: str, local_root: Optional[Path]) -> Path:
    root = local_root or Path(os.environ.get("LOCAL_MODEL_ROOT", "./models"))
    owner_repo = [p for p in model_id.split("/") if p]
    base = root.joinpath(*owner_repo)
    alt = root / ("models--" + "--".join(owner_repo))
    return base if base.exists() else alt


def resolve_local_model_dir(model_id: str, local_root: Optional[Path]) -> Path:
    base = _local_dir_for(model_id, local_root)
    if (base / "config.json").exists():
        return base
    # Hugging Face CLI snapshot layout: models--<owner>--<repo>/{refs,snapshots,blobs}
    refs = base / "refs" / "main"
    snaps = base / "snapshots"
    if refs.exists():
        try:
            commit = refs.read_text(encoding="utf-8").strip()
            cand = snaps / commit
            if (cand / "config.json").exists():
                return cand
        except Exception:
            pass
    if snaps.exists():
        # Pick first snapshot that contains config.json
        for p in sorted(snaps.iterdir()):
            if (p / "config.json").exists():
                return p
    return base


def load_model_and_tokenizer(model_id: str, local_root: Optional[Path] = None):
    """Strictly load BGE-M3 via local FlagEmbedding BGEM3FlagModel directory.
    No fallback or remote fetch. If unavailable, raise.
    """
    try:
        from FlagEmbedding import BGEM3FlagModel
    except Exception as e:
        raise ImportError("FlagEmbedding BGEM3FlagModel is required for BGE-M3; please install FlagEmbedding.") from e
    local_dir = resolve_local_model_dir(model_id, local_root)
    if not local_dir.exists():
        raise FileNotFoundError(f"Local BGEM3 directory not found: {local_dir}")
    try:
        model = BGEM3FlagModel(str(local_dir), use_fp16=True)
    except Exception as e:
        raise RuntimeError(f"Failed to load BGEM3FlagModel from {local_dir}: {e}")
    return model, None


def embed_texts(model, tokenizer, texts: List[str], batch_size: int = 16) -> np.ndarray:
    """Compute embeddings using FlagEmbedding BGEM3FlagModel."""
    out = model.encode(texts, batch_size=batch_size)
    dense = out["dense_vecs"]
    arr = np.asarray(dense, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
    return arr / norms


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # a: (d,), b: (n,d)
    a_norm = a / (np.linalg.norm(a) + 1e-9)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return b_norm @ a_norm


def load_predecessor_memories(json_path: Path) -> dict:
    data = json.load(json_path.open("r", encoding="utf-8"))
    # project -> [{instance_id, memories: [...]}, ...]
    index = {}
    for project, entries in data.items():
        for e in entries:
            iid = e.get("instance_id")
            mems = e.get("memories", [])
            index[iid] = mems
    return index


def pick_memories(mems: List[dict]) -> Tuple[List[str], List[str]]:
    contents = []
    titles = []
    for m in mems:
        # each memory item is expected to be dict with title/content
        titles.append(m.get("title", ""))
        contents.append(m.get("content", ""))
    return titles, contents


def resolve_processed_file(root: Path, iid: str) -> Path:
    """
    Locate the trajectory file corresponding to iid in processed_trajs_pure.
    Priority: _1_processed.json > _2_processed.json > first match.
    """
    dir_path = root / "memory" / "processed_trajs_pure"
    logging.debug("[resolve_processed_file] dir_path=%s", str(dir_path))
    candidates = sorted(dir_path.glob(f"{iid}*_processed.json"))
    if not candidates:
        raise FileNotFoundError(f"processed traj not found for instance_id: {iid} in {dir_path}")
    def rank(p: Path) -> int:
        name = p.name
        if name.endswith("_1_processed.json"):
            return 0
        if name.endswith("_2_processed.json"):
            return 1
        return 2
    candidates.sort(key=rank)
    return candidates[0]


def load_problem_statement_from_processed(root: Path, iid: str) -> str:
    """
    Extract problem_statement from trajectory file in processed_trajs_pure:
    - Primary: get content from second element (must have role=="user")
    - Fallback: scan for first element with role=="user"
    - Raise error if neither is available
    """
    fp = resolve_processed_file(root, iid)
    data = json.loads(fp.read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) < 2:
        raise ValueError(f"invalid processed traj format (expect list with >=2 items): {fp}")
    second = data[1]
    if isinstance(second, dict) and second.get("role") == "user":
        return str(second.get("content", ""))
    for msg in data:
        if isinstance(msg, dict) and msg.get("role") == "user":
            return str(msg.get("content", ""))
    raise ValueError(f"user content not found in processed traj: {fp}")


def load_offline_index(index_dir: Path, iid: str):
    """Offline index loader (not used by recall during PPO training)."""
    path = index_dir / f"{iid}.npz"
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=True)
    mem_embs = data["embeddings"]
    titles = list(data["titles"]) if "titles" in data.files else [""] * len(mem_embs)
    return mem_embs, titles


def recall_for_instance(iid: str, query_text: str, mems: List[dict], model, tokenizer, index_dir: Path = None):
    """Compute recall strictly via current embedding model (no offline index)."""
    titles, contents = pick_memories(mems)
    if not contents:
        return []
    mem_embs = embed_texts(model, tokenizer, contents)
    q_emb = embed_texts(model, tokenizer, [query_text])[0]
    scores = cosine_similarity(q_emb, mem_embs)
    order = np.argsort(-scores)
    result = []
    for idx in order:
        result.append((int(idx) + 1, titles[idx], float(scores[idx])))
    return result


def main():
    parser = argparse.ArgumentParser(description="BGE-M3 embeddings recall over predecessor memories")
    parser.add_argument("--instance_id", required=False, help="Target instance id to query")
    parser.add_argument("--process_all", action="store_true", help="Run recall for all instances and write JSON files")
    parser.add_argument("--use_mirror", action="store_true", help="Use HF mirror for downloads")
    parser.add_argument("--top_k", type=int, default=20, help="Print top-k results (single instance mode only)")
    parser.add_argument("--index_dir", default="embeddings/index", help="Offline index directory")
    args = parser.parse_args()

    setup_hf_mirror(args.use_mirror)

    root = Path(__file__).resolve().parents[1]
    preds_json = root / "scripts" / "predecessor_memories_by_project.json"
    preds = load_predecessor_memories(preds_json)

    print("Loading model...", MODEL_ID)
    model, tok = load_model_and_tokenizer(MODEL_ID)
    print("Model loaded.")

    index_dir = root / args.index_dir

    if args.process_all:
        targets = sorted(preds.keys())
        parent_dir = index_dir.parent
        out_dir = parent_dir / "recall_result"
        out_dir.mkdir(parents=True, exist_ok=True)
        total = len(targets)
        print(f"[Batch Recall] instances={total} | index_dir={index_dir} | out_dir={out_dir}")
        for idx, iid in enumerate(targets, start=1):
            query = load_problem_statement_from_processed(root, iid)
            mems = preds.get(iid, [])
            triples = recall_for_instance(iid, query, mems, model, tok, index_dir=index_dir)
            payload = [[int(m_idx), str(title), float(score)] for (m_idx, title, score) in triples]
            out_path = out_dir / f"{iid}.json"
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[Done][{idx}/{total}] {iid} → {out_path} | rows={len(payload)}")
        print(f"[Summary] total={total} | ok={total} | fail=0")
        return

    # Single instance mode
    if not args.instance_id:
        print("instance_id is required unless --process_all is set")
        return
    if args.instance_id not in preds:
        print(f"instance_id not found in predecessor memories: {args.instance_id}")
        sys.exit(2)

    try:
        query = load_problem_statement_from_processed(root, args.instance_id)
    except Exception as e:
        print(f"failed to load problem_statement from processed trajs for {args.instance_id}: {e}")
        sys.exit(2)
    mems = preds[args.instance_id]
    results = recall_for_instance(args.instance_id, query, mems, model, tok, index_dir=index_dir)
    if not results:
        print("No memories available for this instance.")
        return

    for i, (m_idx, m_title, score) in enumerate(results[:args.top_k], start=1):
        print(f"{i}. ({m_idx}, {m_title}, {score:.6f})")


if __name__ == "__main__":
    main()