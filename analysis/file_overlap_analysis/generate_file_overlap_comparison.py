#!/usr/bin/env python3
"""
Integrated File Overlap Analysis

This script combines three analyses:
1. Memory Set file overlap analysis
2. General Set (baseline) file overlap analysis  
3. Memory count distribution analysis

It generates detailed statistics matching the paper's Table 4.
"""

import json
from pathlib import Path
from collections import defaultdict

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


def analyze_memory_set_overlap():
    """
    Analysis 1: Memory Set - Cases with/without file overlap
    """
    print("Running Memory Set Analysis...")
    cases = load_json(GROUND_TRUTH_PATH)['cases']
    predecessor_memories = load_json(PREDECESSOR_MEMORIES_PATH)
    modified_files = load_json(MODIFIED_FILES_PATH)
    project_map = load_json(INSTANCE_TO_PROJECT_MAP_PATH)
    
    results_by_project = defaultdict(lambda: {'with_overlap': 0, 'without_overlap': 0})
    
    for case in cases:
        instance_id = case['instance_id']
        rankings = case.get('rankings', {})
        
        if not rankings:
            continue
        
        project_name = project_map.get(instance_id, 'unknown')
        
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
        source_iids = set()
        
        for memory_id_str in rankings.keys():
            memory_id = int(memory_id_str)
            if memory_id in memory_dict:
                source_iid = memory_dict[memory_id].get('source_iid')
                if source_iid:
                    source_iids.add(source_iid)
        
        if not source_iids:
            continue
        
        current_files = set(modified_files[instance_id])
        
        for source_iid in source_iids:
            if source_iid not in modified_files:
                continue
            
            source_files = set(modified_files[source_iid])
            
            if current_files & source_files:
                results_by_project[project_name]['with_overlap'] += 1
            else:
                results_by_project[project_name]['without_overlap'] += 1
    
    return results_by_project


def analyze_general_set_overlap():
    """
    Analysis 2: All-Pair Set (Baseline) - Predecessors with/without file overlap
    """
    print("Running All-Pair Set (Baseline) Analysis...")
    cases = load_json(GROUND_TRUTH_PATH)['cases']
    grouped_instances = load_json(GROUPED_INSTANCES_PATH)
    modified_files = load_json(MODIFIED_FILES_PATH)
    project_map = load_json(INSTANCE_TO_PROJECT_MAP_PATH)
    
    results_by_project = defaultdict(lambda: {'with_overlap': 0, 'without_overlap': 0})
    
    for case in cases:
        instance_id = case['instance_id']
        project_name = project_map.get(instance_id, 'unknown')
        project_key = project_name.replace('/', '__')
        
        if project_key not in grouped_instances or instance_id not in modified_files:
            continue
        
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
            
            if current_files & pred_files:
                results_by_project[project_name]['with_overlap'] += 1
            else:
                results_by_project[project_name]['without_overlap'] += 1
    
    return results_by_project


def analyze_memory_count_distribution():
    """
    Analysis 3: Memory Count - Memories from cases with/without file overlap
    """
    print("Running Memory Count Distribution Analysis...")
    cases = load_json(GROUND_TRUTH_PATH)['cases']
    predecessor_memories = load_json(PREDECESSOR_MEMORIES_PATH)
    modified_files = load_json(MODIFIED_FILES_PATH)
    project_map = load_json(INSTANCE_TO_PROJECT_MAP_PATH)
    
    results_by_project = defaultdict(lambda: {'with_overlap': 0, 'without_overlap': 0})
    
    for case in cases:
        instance_id = case['instance_id']
        rankings = case.get('rankings', {})
        
        if not rankings:
            continue
        
        project_name = project_map.get(instance_id, 'unknown')
        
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
        source_iid_to_memory_count = defaultdict(int)
        
        for memory_id_str in rankings.keys():
            memory_id = int(memory_id_str)
            if memory_id in memory_dict:
                source_iid = memory_dict[memory_id].get('source_iid')
                if source_iid:
                    source_iid_to_memory_count[source_iid] += 1
        
        if not source_iid_to_memory_count:
            continue
        
        current_files = set(modified_files[instance_id])
        
        for source_iid, count in source_iid_to_memory_count.items():
            if source_iid not in modified_files:
                continue
            
            source_files = set(modified_files[source_iid])
            
            if current_files & source_files:
                results_by_project[project_name]['with_overlap'] += count
            else:
                results_by_project[project_name]['without_overlap'] += count
    
    return results_by_project


def save_statistics(memory_results, baseline_results, count_results):
    """
    Save detailed statistics to text files
    """
    all_projects = sorted(set(memory_results.keys()) | set(baseline_results.keys()) | set(count_results.keys()))
    
    summary_path = OUTPUT_DIR / 'summary_all_analyses.txt'
    with summary_path.open('w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("FILE OVERLAP ANALYSIS - COMPREHENSIVE SUMMARY\n")
        f.write("=" * 100 + "\n\n")
        
        for project in all_projects:
            f.write(f"\nProject: {project}\n")
            f.write("-" * 100 + "\n")
            
            mem_data = memory_results.get(project, {'with_overlap': 0, 'without_overlap': 0})
            mem_total = mem_data['with_overlap'] + mem_data['without_overlap']
            mem_with_pct = round((mem_data['with_overlap'] / mem_total * 100) if mem_total > 0 else 0, 1)
            
            f.write(f"  Memory Set Cases:\n")
            f.write(f"    With file overlap:    {mem_data['with_overlap']:5d} ({mem_with_pct:5.1f}%)\n")
            f.write(f"    Without file overlap: {mem_data['without_overlap']:5d}\n")
            f.write(f"    Total:                {mem_total:5d}\n\n")
            
            base_data = baseline_results.get(project, {'with_overlap': 0, 'without_overlap': 0})
            base_total = base_data['with_overlap'] + base_data['without_overlap']
            base_with_pct = round((base_data['with_overlap'] / base_total * 100) if base_total > 0 else 0, 1)
            
            f.write(f"  All-Pair Set Predecessors:\n")
            f.write(f"    With file overlap:    {base_data['with_overlap']:5d} ({base_with_pct:5.1f}%)\n")
            f.write(f"    Without file overlap: {base_data['without_overlap']:5d}\n")
            f.write(f"    Total:                {base_total:5d}\n\n")
            
            count_data = count_results.get(project, {'with_overlap': 0, 'without_overlap': 0})
            count_total = count_data['with_overlap'] + count_data['without_overlap']
            count_with_pct = round((count_data['with_overlap'] / count_total * 100) if count_total > 0 else 0, 1)
            
            f.write(f"  Memory Count:\n")
            f.write(f"    From cases with overlap:    {count_data['with_overlap']:5d} ({count_with_pct:5.1f}%)\n")
            f.write(f"    From cases without overlap: {count_data['without_overlap']:5d}\n")
            f.write(f"    Total:                      {count_total:5d}\n\n")

            task_pair_amp = round(mem_with_pct / base_with_pct, 1) if base_with_pct > 0 else float('inf')
            per_mem_amp = round(count_with_pct / mem_with_pct, 2) if mem_with_pct > 0 else float('inf')
            f.write(f"  Summary:\n")
            f.write(f"    Task Pair Level:   Mem.Set={mem_with_pct:.1f}%, All-Pair={base_with_pct:.1f}%, Amp.={task_pair_amp:.1f}x\n")
            f.write(f"    Per-Memory Level:  From Overlap={count_with_pct:.1f}%, Amp.={per_mem_amp:.2f}x\n")

        overall_mem = {'with_overlap': 0, 'without_overlap': 0}
        overall_base = {'with_overlap': 0, 'without_overlap': 0}
        overall_count = {'with_overlap': 0, 'without_overlap': 0}
        for project in all_projects:
            for key in ('with_overlap', 'without_overlap'):
                overall_mem[key] += memory_results.get(project, {'with_overlap': 0, 'without_overlap': 0})[key]
                overall_base[key] += baseline_results.get(project, {'with_overlap': 0, 'without_overlap': 0})[key]
                overall_count[key] += count_results.get(project, {'with_overlap': 0, 'without_overlap': 0})[key]

        overall_mem_total = overall_mem['with_overlap'] + overall_mem['without_overlap']
        overall_base_total = overall_base['with_overlap'] + overall_base['without_overlap']
        overall_count_total = overall_count['with_overlap'] + overall_count['without_overlap']
        overall_mem_pct = round((overall_mem['with_overlap'] / overall_mem_total * 100) if overall_mem_total > 0 else 0, 1)
        overall_base_pct = round((overall_base['with_overlap'] / overall_base_total * 100) if overall_base_total > 0 else 0, 1)
        overall_count_pct = round((overall_count['with_overlap'] / overall_count_total * 100) if overall_count_total > 0 else 0, 1)
        overall_task_amp = round(overall_mem_pct / overall_base_pct, 1) if overall_base_pct > 0 else float('inf')
        overall_per_mem_amp = round(overall_count_pct / overall_mem_pct, 2) if overall_mem_pct > 0 else float('inf')

        f.write(f"\n{'=' * 100}\n")
        f.write(f"Overall:\n")
        f.write(f"    Task Pair Level:   Mem.Set={overall_mem_pct:.1f}%, All-Pair={overall_base_pct:.1f}%, Amp.={overall_task_amp:.1f}x\n")
        f.write(f"    Per-Memory Level:  From Overlap={overall_count_pct:.1f}%, Amp.={overall_per_mem_amp:.2f}x\n")
    
    print(f"Statistics saved to {summary_path}")


def main():
    print("=" * 80)
    print("INTEGRATED FILE OVERLAP ANALYSIS")
    print("=" * 80)
    print()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    memory_results = analyze_memory_set_overlap()
    baseline_results = analyze_general_set_overlap()
    count_results = analyze_memory_count_distribution()
    
    print()
    save_statistics(memory_results, baseline_results, count_results)
    
    print()
    print("=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"  - Statistics: summary_all_analyses.txt")


if __name__ == '__main__':
    main()
