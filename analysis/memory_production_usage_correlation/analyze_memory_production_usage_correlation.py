#!/usr/bin/env python3
"""
Memory Production vs Usage Correlation Analysis

This script analyzes the correlation between:
- Memory Production: Number of memories produced by each case
- Memory Usage: Number of distinct subsequent cases that use those memories
"""

import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).parent

MEMORY_DIR = ROOT / 'memory' / 'memory_bugfix_0109'
RELATED_MEMORIES_FILE = ROOT / 'scripts' / 'related_memories_with_source_iid.json'
PROJECT_MAP_FILE = ROOT / 'memory' / 'instance_to_project_map.json'
GROUPED_INSTANCES_FILE = ROOT / 'scripts' / 'grouped_instances_by_project.json'


def load_json(path):
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def load_memory_counts():
    """
    Load memory production counts: number of memories produced by each case
    """
    memory_counts = {}
    
    for file_path in MEMORY_DIR.glob('instance_*_memories.json'):
        filename = file_path.name
        
        if filename.startswith('instance_') and filename.endswith('_memories.json'):
            parts = filename[len('instance_'):-len('.json')].rsplit('_', 2)
            if len(parts) >= 3 and parts[-2] in ['1', '2'] and parts[-1] == 'memories':
                instance_id = 'instance_' + '_'.join(parts[:-2])
            else:
                continue
            
            try:
                memories = load_json(file_path)
                memory_counts[instance_id] = len(memories)
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                continue
    
    return memory_counts


def count_memory_usage():
    """
    Count memory usage: number of distinct subsequent cases that use memories from each case
    """
    data = load_json(RELATED_MEMORIES_FILE)
    
    usage_counts = defaultdict(int)
    
    for instance_id, memories in data.items():
        source_iids_in_this_case = set()
        for memory in memories:
            source_iid = memory.get('source_iid')
            if source_iid:
                source_iids_in_this_case.add(source_iid)
        
        for source_iid in source_iids_in_this_case:
            usage_counts[source_iid] += 1
    
    return dict(usage_counts)


def analyze_correlation(memory_counts, usage_counts, project_map):
    """
    Analyze correlation between memory production and usage counts, grouped by project
    """
    grouped_instances = load_json(GROUPED_INSTANCES_FILE)
    
    last_instances = set()
    for project, instance_list in grouped_instances.items():
        if len(instance_list) > 0:
            last_instance_id = instance_list[-1][0]
            last_instances.add(last_instance_id)
    
    results_by_project = defaultdict(lambda: {'production': [], 'usage': []})
    
    for instance_id, prod_count in memory_counts.items():
        if instance_id in last_instances:
            continue
        
        project = project_map.get(instance_id, 'Unknown')
        usage_count = usage_counts.get(instance_id, 0)
        
        results_by_project[project]['production'].append(prod_count)
        results_by_project[project]['usage'].append(usage_count)
    
    return dict(results_by_project)


def calculate_statistics(production, usage):
    """
    Calculate correlation statistics
    """
    if len(production) < 2:
        return {
            'pearson_r': 0.0,
            'pearson_p': 1.0,
            'n_samples': len(production),
            'mean_production': 0.0,
            'mean_usage': 0.0
        }
    
    pearson_r, pearson_p = stats.pearsonr(production, usage)
    
    return {
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'n_samples': len(production),
        'mean_production': np.mean(production),
        'mean_usage': np.mean(usage)
    }


def save_statistics(results_by_project):
    """
    Save correlation statistics to a text file
    """
    print("Saving statistics...")
    
    summary_path = OUTPUT_DIR / 'correlation_statistics.txt'
    
    all_production = []
    all_usage = []
    
    with summary_path.open('w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("MEMORY PRODUCTION VS USAGE CORRELATION - COMPREHENSIVE SUMMARY\n")
        f.write("=" * 100 + "\n\n")
        
        for project in sorted(results_by_project.keys()):
            data = results_by_project[project]
            production = data['production']
            usage = data['usage']
            all_production.extend(production)
            all_usage.extend(usage)
            stats_info = calculate_statistics(production, usage)
            
            n = stats_info['n_samples']
            r = stats_info['pearson_r']
            p = stats_info['pearson_p']
            direction = "negative" if r < 0 else "positive"
            sig = "significant" if p < 0.05 else "not significant"
            
            f.write(f"Project: {project}\n")
            f.write("-" * 100 + "\n")
            f.write(f"  Tasks analyzed:               {n}\n")
            f.write(f"  Avg production count:         {stats_info['mean_production']:.2f}\n")
            f.write(f"  Avg downstream reuse count:   {stats_info['mean_usage']:.2f}\n")
            f.write(f"\n  Pearson Correlation:\n")
            f.write(f"    r = {r:+.3f}  ({direction})\n")
            f.write(f"    p = {p:.3f}   ({sig})\n")
            f.write(f"\n  Summary:  n={n}, r={r:+.3f}, p={p:.3f}\n")
            f.write("\n")
        
        f.write("=" * 100 + "\n")
        
        if len(all_production) >= 2:
            overall_r, overall_p = stats.pearsonr(all_production, all_usage)
            overall_n = len(all_production)
            overall_dir = "negative" if overall_r < 0 else "positive"
            overall_sig = "significant" if overall_p < 0.05 else "not significant"
            f.write(f"Overall:\n")
            f.write(f"    n={overall_n}, r={overall_r:+.3f}, p={overall_p:.3f} ({overall_dir}, {overall_sig})\n")
    
    print(f"Statistics saved to: {summary_path}")


def main():
    print("=" * 80)
    print("MEMORY PRODUCTION VS USAGE CORRELATION ANALYSIS")
    print("=" * 80)
    print()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("Loading project map...")
    project_map = load_json(PROJECT_MAP_FILE)
    
    print("Loading memory production counts...")
    memory_counts = load_memory_counts()
    print(f"Found {len(memory_counts)} instances with memory production data")
    
    print("Counting memory usage...")
    usage_counts = count_memory_usage()
    print(f"Found {len(usage_counts)} instances with memory usage data")
    
    print("Analyzing correlation...")
    results_by_project = analyze_correlation(memory_counts, usage_counts, project_map)
    print(f"\nFound data for {len(results_by_project)} projects:")
    
    for project in sorted(results_by_project.keys()):
        n_samples = len(results_by_project[project]['production'])
        print(f"  - {project}: {n_samples} instances")
    
    print()
    save_statistics(results_by_project)
    
    print()
    print("=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"  - Statistics: correlation_statistics.txt")


if __name__ == '__main__':
    main()
