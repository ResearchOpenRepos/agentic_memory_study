#!/usr/bin/env python3
"""
Jaccard Similarity Analysis

This script analyzes Jaccard similarity between Memory Set and All-Pair Set,
and generates statistics matching the paper's Table 5.
"""

import json
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).parent

GROUND_TRUTH_PATH = ROOT / 'analysis' / 'embedding_ranking_result.json'
PREDECESSOR_MEMORIES_PATH = ROOT / 'scripts' / 'predecessor_memories_by_project_with_iid.json'
GROUPED_INSTANCES_PATH = ROOT / 'scripts' / 'grouped_instances_by_project.json'
MODIFIED_FILES_PATH = ROOT / 'memory' / 'modified_files_by_instance.json'
INSTANCE_TO_PROJECT_MAP_PATH = ROOT / 'memory' / 'instance_to_project_map.json'


def load_json(path):
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def jaccard_similarity(set1: set, set2: set) -> float:
    if len(set1) == 0 and len(set2) == 0:
        return 0.0
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    if union == 0:
        return 0.0
    return intersection / union


def analyze_jaccard_similarity():
    """
    Analyze Jaccard similarity for Memory Set vs All-Pair Set
    """
    print("Loading data...")
    cases = load_json(GROUND_TRUTH_PATH)['cases']
    predecessor_memories = load_json(PREDECESSOR_MEMORIES_PATH)
    grouped_instances = load_json(GROUPED_INSTANCES_PATH)
    modified_files = load_json(MODIFIED_FILES_PATH)
    project_map = load_json(INSTANCE_TO_PROJECT_MAP_PATH)
    
    results_by_project = defaultdict(lambda: {
        'in_memory_similarities': [],
        'not_in_memory_similarities': [],
        'all_similarities': []
    })
    
    print(f"Processing {len(cases)} cases...")
    
    for case in cases:
        instance_id = case['instance_id']
        rankings = case.get('rankings', {})
        
        project_name = project_map.get(instance_id, 'unknown')
        project_key = project_name.replace('/', '__')
        
        if project_key not in grouped_instances:
            continue
        
        project_memories = None
        for proj, instances in predecessor_memories.items():
            for inst in instances:
                if inst['instance_id'] == instance_id:
                    project_memories = inst['memories']
                    break
            if project_memories is not None:
                break
        
        if project_memories is None or instance_id not in modified_files:
            continue
        
        memory_dict = {m['memory_id']: m for m in project_memories}
        ranked_memory_ids = set(int(mid) for mid in rankings.keys())
        
        project_instances = grouped_instances[project_key]
        current_idx = None
        for idx, (iid, timestamp) in enumerate(project_instances):
            if iid == instance_id:
                current_idx = idx
                break
        
        if current_idx is None or current_idx == 0:
            continue
        
        current_files = set(modified_files[instance_id])
        predecessor_instances = project_instances[:current_idx]
        
        for pred_iid, pred_timestamp in predecessor_instances:
            if pred_iid not in modified_files:
                continue
            
            pred_files = set(modified_files[pred_iid])
            jaccard_sim = jaccard_similarity(current_files, pred_files)
            
            results_by_project[project_name]['all_similarities'].append(jaccard_sim)
            
            pred_memories_in_ranking = False
            for mem in project_memories:
                if mem.get('source_iid') == pred_iid and mem['memory_id'] in ranked_memory_ids:
                    pred_memories_in_ranking = True
                    break
            
            if pred_memories_in_ranking:
                results_by_project[project_name]['in_memory_similarities'].append(jaccard_sim)
            else:
                results_by_project[project_name]['not_in_memory_similarities'].append(jaccard_sim)
    
    return results_by_project


def save_statistics(results_by_project):
    print("Saving statistics...")
    
    projects = sorted(results_by_project.keys())
    stats_path = OUTPUT_DIR / 'jaccard_similarity_statistics.txt'
    
    all_mem_sims = []
    all_all_sims = []
    
    with stats_path.open('w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("JACCARD SIMILARITY ANALYSIS - COMPREHENSIVE SUMMARY\n")
        f.write("=" * 100 + "\n\n")
        
        for project in projects:
            data = results_by_project[project]
            mem_sims = np.array(data['in_memory_similarities'])
            all_sims = np.array(data['all_similarities'])
            
            all_mem_sims.extend(mem_sims.tolist())
            all_all_sims.extend(all_sims.tolist())
            
            mem_avg = float(np.mean(mem_sims)) if len(mem_sims) > 0 else 0.0
            all_avg = float(np.mean(all_sims)) if len(all_sims) > 0 else 0.0
            
            mem_overlap = mem_sims[mem_sims > 0]
            all_overlap = all_sims[all_sims > 0]
            mem_overlap_avg = float(np.mean(mem_overlap)) if len(mem_overlap) > 0 else None
            all_overlap_avg = float(np.mean(all_overlap)) if len(all_overlap) > 0 else None
            
            mem_disp = round(mem_avg, 3)
            all_disp = round(all_avg, 3)
            ratio_all = f"{mem_avg / all_avg:.1f}" if all_avg > 0 and mem_avg > 0 else "--"
            
            mem_o_disp = round(mem_overlap_avg, 3) if mem_overlap_avg is not None else None
            all_o_disp = round(all_overlap_avg, 3) if all_overlap_avg is not None else None
            if mem_overlap_avg is not None and all_overlap_avg is not None and all_overlap_avg > 0:
                ratio_overlap = f"{mem_overlap_avg / all_overlap_avg:.1f}"
            else:
                ratio_overlap = "--"
            
            f.write(f"Project: {project}\n")
            f.write("-" * 100 + "\n")
            
            f.write(f"  All Pairs:\n")
            f.write(f"    Memory Set avg Jaccard:    {mem_disp:.3f}  (n={len(mem_sims)})\n")
            f.write(f"    All-Pair Set avg Jaccard:  {all_disp:.3f}  (n={len(all_sims)})\n")
            
            f.write(f"\n  Overlapping Pairs (J>0):\n")
            if mem_o_disp is not None:
                f.write(f"    Memory Set avg Jaccard:    {mem_o_disp:.3f}  (n={len(mem_overlap)})\n")
            else:
                f.write(f"    Memory Set avg Jaccard:    --     (n=0)\n")
            if all_o_disp is not None:
                f.write(f"    All-Pair Set avg Jaccard:  {all_o_disp:.3f}  (n={len(all_overlap)})\n")
            else:
                f.write(f"    All-Pair Set avg Jaccard:  --     (n=0)\n")
            
            f.write(f"\n  Summary:\n")
            f.write(f"    All Pairs:        Mem={mem_disp:.3f}, All-Pair={all_disp:.3f}, Ratio={ratio_all}x\n")
            mem_o_str = f"{mem_o_disp:.3f}" if mem_o_disp is not None else "--"
            all_o_str = f"{all_o_disp:.3f}" if all_o_disp is not None else "--"
            f.write(f"    Overlapping (J>0): Mem={mem_o_str}, All-Pair={all_o_str}, Ratio={ratio_overlap}x\n")
            f.write("\n")
        
        f.write("=" * 100 + "\n")
        
        all_mem_arr = np.array(all_mem_sims)
        all_all_arr = np.array(all_all_sims)
        
        ov_mem_raw = float(np.mean(all_mem_arr)) if len(all_mem_arr) > 0 else 0.0
        ov_all_raw = float(np.mean(all_all_arr)) if len(all_all_arr) > 0 else 0.0
        ov_mem_avg = round(ov_mem_raw, 3)
        ov_all_avg = round(ov_all_raw, 3)
        ov_ratio = f"{ov_mem_raw / ov_all_raw:.1f}" if ov_all_raw > 0 else "--"
        
        ov_mem_overlap = all_mem_arr[all_mem_arr > 0]
        ov_all_overlap = all_all_arr[all_all_arr > 0]
        ov_mem_o_raw = float(np.mean(ov_mem_overlap)) if len(ov_mem_overlap) > 0 else 0.0
        ov_all_o_raw = float(np.mean(ov_all_overlap)) if len(ov_all_overlap) > 0 else 0.0
        ov_mem_o = round(ov_mem_o_raw, 3)
        ov_all_o = round(ov_all_o_raw, 3)
        ov_ratio_o = f"{ov_mem_o_raw / ov_all_o_raw:.1f}" if ov_all_o_raw > 0 else "--"
        
        f.write(f"Overall:\n")
        f.write(f"    All Pairs:        Mem={ov_mem_avg:.3f}, All-Pair={ov_all_avg:.3f}, Ratio={ov_ratio}x\n")
        f.write(f"    Overlapping (J>0): Mem={ov_mem_o:.3f}, All-Pair={ov_all_o:.3f}, Ratio={ov_ratio_o}x\n")
    
    print(f"Statistics saved to: {stats_path}")


def main():
    print("=" * 80)
    print("JACCARD SIMILARITY ANALYSIS")
    print("=" * 80)
    print()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    results = analyze_jaccard_similarity()
    
    print(f"\nFound data for {len(results)} projects:")
    for project in sorted(results.keys()):
        data = results[project]
        print(f"  - {project}: {len(data['in_memory_similarities'])} memory pairs, "
              f"{len(data['all_similarities'])} all pairs")
    
    print()
    save_statistics(results)
    
    print()
    print("=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"  - Statistics: jaccard_similarity_statistics.txt")


if __name__ == '__main__':
    main()
