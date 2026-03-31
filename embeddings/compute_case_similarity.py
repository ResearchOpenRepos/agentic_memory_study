#!/usr/bin/env python3

import json
import os
from pathlib import Path
from typing import List, Dict
from collections import defaultdict
import numpy as np
from tqdm import tqdm

MODEL_ID = "BAAI/bge-m3"
ROOT = Path(__file__).resolve().parents[1]
PROBLEM_STATEMENTS_DIR = ROOT / "embeddings" / "problem_statements"
INSTANCE_MAP_FILE = ROOT / "memory" / "instance_to_project_map.json"
OUTPUT_DIR = ROOT / "embeddings" / "case_similarity"


def resolve_local_model_dir(model_id: str) -> Path:
    local_root = Path(os.environ.get("LOCAL_MODEL_ROOT", "./models"))
    owner_repo = [p for p in model_id.split("/") if p]
    base = local_root.joinpath(*owner_repo)
    alt = local_root / ("models--" + "--".join(owner_repo))
    
    if base.exists():
        return base
    if alt.exists():
        snapshots = alt / "snapshots"
        if snapshots.exists():
            subdirs = [d for d in snapshots.iterdir() if d.is_dir()]
            if subdirs:
                return subdirs[0]
        return alt
    raise FileNotFoundError(f"Local model directory not found: {base} or {alt}")


def load_model():
    try:
        from FlagEmbedding import BGEM3FlagModel
    except Exception as e:
        raise ImportError("FlagEmbedding BGEM3FlagModel is required; please install FlagEmbedding.") from e
    
    local_dir = resolve_local_model_dir(MODEL_ID)
    print(f"Loading model from: {local_dir}")
    
    if not local_dir.exists():
        raise FileNotFoundError(f"Local BGEM3 directory not found: {local_dir}")
    
    try:
        model = BGEM3FlagModel(str(local_dir), use_fp16=True)
    except Exception as e:
        raise RuntimeError(f"Failed to load BGEM3FlagModel from {local_dir}: {e}")
    
    return model


def embed_texts(model, texts: List[str], batch_size: int = 16) -> np.ndarray:
    out = model.encode(texts, batch_size=batch_size)
    dense = out["dense_vecs"]
    arr = np.asarray(dense, dtype=np.float32)
    return arr


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def load_problem_statement(iid: str) -> str:
    file_path = PROBLEM_STATEMENTS_DIR / f"{iid}.txt"
    if not file_path.exists():
        return ""
    return file_path.read_text(encoding='utf-8')


def compute_project_similarities(project: str, instance_ids: List[str], model) -> Dict:
    print(f"\nProcessing project: {project}")
    print(f"  Total instances: {len(instance_ids)}")
    
    valid_instances = []
    problem_statements = []
    
    for iid in instance_ids:
        ps = load_problem_statement(iid)
        if ps:
            valid_instances.append(iid)
            problem_statements.append(ps)
    
    print(f"  Valid instances with problem statements: {len(valid_instances)}")
    
    if len(valid_instances) < 2:
        print(f"  Skipping (need at least 2 instances)")
        return None
    
    print(f"  Computing embeddings...")
    embeddings = embed_texts(model, problem_statements, batch_size=32)
    
    print(f"  Computing pairwise similarities...")
    similarities = []
    
    for i in tqdm(range(len(valid_instances)), desc=f"  {project}"):
        for j in range(i + 1, len(valid_instances)):
            sim = cosine_similarity(embeddings[i], embeddings[j])
            similarities.append({
                'instance_1': valid_instances[i],
                'instance_2': valid_instances[j],
                'similarity': float(sim)
            })
    
    print(f"  Computed {len(similarities)} pairwise similarities")
    
    return {
        'project': project,
        'num_instances': len(valid_instances),
        'num_pairs': len(similarities),
        'similarities': similarities
    }


def main():
    print("=" * 80)
    print("COMPUTING CASE SIMILARITY WITHIN PROJECTS")
    print("=" * 80)
    print()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR}")
    print()
    
    print("Loading instance map...")
    with INSTANCE_MAP_FILE.open('r', encoding='utf-8') as f:
        instance_map = json.load(f)
    
    project_instances = defaultdict(list)
    for iid, project in instance_map.items():
        project_instances[project].append(iid)
    
    print(f"Total projects: {len(project_instances)}")
    print(f"Total instances: {len(instance_map)}")
    print()
    
    print("Loading model...")
    model = load_model()
    print("Model loaded successfully!")
    print()
    
    results_summary = []
    
    for project in sorted(project_instances.keys()):
        instance_ids = project_instances[project]
        
        result = compute_project_similarities(project, instance_ids, model)
        
        if result:
            safe_project_name = project.replace('/', '_')
            output_file = OUTPUT_DIR / f"{safe_project_name}_similarities.json"
            
            with output_file.open('w', encoding='utf-8') as f:
                json.dump(result, f, indent=2)
            
            print(f"  Saved to: {output_file.name}")
            
            results_summary.append({
                'project': project,
                'num_instances': result['num_instances'],
                'num_pairs': result['num_pairs'],
                'avg_similarity': np.mean([s['similarity'] for s in result['similarities']]),
                'max_similarity': np.max([s['similarity'] for s in result['similarities']]),
                'min_similarity': np.min([s['similarity'] for s in result['similarities']])
            })
    
    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    summary_file = OUTPUT_DIR / "summary.json"
    with summary_file.open('w', encoding='utf-8') as f:
        json.dump(results_summary, f, indent=2)
    
    print(f"\nSummary saved to: {summary_file}")
    print()
    
    print(f"{'Project':<40} {'Instances':>10} {'Pairs':>10} {'Avg Sim':>10} {'Max Sim':>10} {'Min Sim':>10}")
    print("-" * 100)
    for r in results_summary:
        print(f"{r['project']:<40} {r['num_instances']:>10} {r['num_pairs']:>10} "
              f"{r['avg_similarity']:>10.4f} {r['max_similarity']:>10.4f} {r['min_similarity']:>10.4f}")
    
    print()
    print("=" * 80)
    print("COMPUTATION COMPLETE")
    print("=" * 80)


if __name__ == '__main__':
    main()
