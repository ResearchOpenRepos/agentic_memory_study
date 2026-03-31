#!/usr/bin/env python3
"""
Similarity-Memory Correlation Analysis

This script analyzes the relationship between problem statement similarity and
the ratio of related memories across different similarity bins.
"""

import json
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).parent
SIMILARITY_DIR = ROOT / "embeddings" / "case_similarity"
RELATED_MEMORIES_FILE = ROOT / "scripts" / "related_memories_extracted.json"
PREDECESSOR_MEMORIES_FILE = ROOT / "scripts" / "predecessor_memories_by_project_with_iid.json"
GROUPED_INSTANCES_FILE = ROOT / "scripts" / "grouped_instances_by_project.json"
INSTANCE_MAP_FILE = ROOT / "memory" / "instance_to_project_map.json"

SIMILARITY_BINS = [
    (0.0, 0.4, "0.0-0.4"),
    (0.4, 0.5, "0.4-0.5"),
    (0.5, 0.6, "0.5-0.6"),
    (0.6, 0.7, "0.6-0.7"),
    (0.7, 0.8, "0.7-0.8"),
    (0.8, 0.9, "0.8-0.9"),
    (0.9, 1.01, "0.9-1.0")
]


def load_data():
    print("Loading data files...")
    
    with INSTANCE_MAP_FILE.open('r', encoding='utf-8') as f:
        instance_map = json.load(f)
    
    with RELATED_MEMORIES_FILE.open('r', encoding='utf-8') as f:
        related_memories = json.load(f)
    
    with PREDECESSOR_MEMORIES_FILE.open('r', encoding='utf-8') as f:
        predecessor_data = json.load(f)
    
    with GROUPED_INSTANCES_FILE.open('r', encoding='utf-8') as f:
        grouped_instances = json.load(f)
    
    predecessor_memories = {}
    for project_name, cases in predecessor_data.items():
        normalized_project = project_name.replace('__', '/')
        for case in cases:
            iid = case.get('instance_id')
            memories = case.get('memories', [])
            predecessor_memories[iid] = memories
    
    print(f"  Loaded {len(instance_map)} instances")
    print(f"  Loaded {len(related_memories)} instances with related memories")
    print(f"  Loaded {len(predecessor_memories)} instances with predecessor memories")
    print(f"  Loaded {len(grouped_instances)} projects with grouped instances")
    
    return instance_map, related_memories, predecessor_memories, grouped_instances


def load_project_similarities(project: str) -> Dict[Tuple[str, str], float]:
    safe_project_name = project.replace('/', '_')
    similarity_file = SIMILARITY_DIR / f"{safe_project_name}_similarities.json"
    
    if not similarity_file.exists():
        return {}
    
    with similarity_file.open('r', encoding='utf-8') as f:
        data = json.load(f)
    
    similarity_map = {}
    for item in data['similarities']:
        iid1 = item['instance_1']
        iid2 = item['instance_2']
        sim = item['similarity']
        similarity_map[(iid1, iid2)] = sim
        similarity_map[(iid2, iid1)] = sim
    
    return similarity_map


def get_similarity(sim_map: Dict, iid1: str, iid2: str) -> float:
    return sim_map.get((iid1, iid2), sim_map.get((iid2, iid1), 0.0))


def analyze_project(project: str, instance_map: Dict, related_memories: Dict, 
                    predecessor_memories: Dict, grouped_instances: Dict) -> Dict:
    print(f"  Analyzing project: {project}")
    
    project_instances = [iid for iid, proj in instance_map.items() if proj == project]
    
    similarity_map = load_project_similarities(project)
    if not similarity_map:
        print(f"    No similarity data found, skipping")
        return None
    
    safe_key = project.replace('/', '__')
    inst_list = grouped_instances.get(safe_key, [])
    if not inst_list:
        print(f"    No grouped instances found, skipping")
        return None
    
    stats_by_bin = {bin_label: {'related': 0, 'not_related': 0} 
                    for _, _, bin_label in SIMILARITY_BINS}
    
    total_pairs_analyzed = 0
    
    for idx in range(1, len(inst_list)):
        target_iid = inst_list[idx][0]
        
        related_memory_ids = set()
        if target_iid in related_memories:
            related_memory_ids = set(m['memory_id'] for m in related_memories[target_iid])
        
        pred_mems = predecessor_memories.get(target_iid, [])
        related_source_iids = set()
        for mem in pred_mems:
            memory_id = mem.get('memory_id')
            source_iid = mem.get('source_iid')
            if memory_id in related_memory_ids and source_iid:
                related_source_iids.add(source_iid)
        
        for j in range(idx):
            pred_iid = inst_list[j][0]
            sim = get_similarity(similarity_map, target_iid, pred_iid)
            
            is_related = pred_iid in related_source_iids
            
            for low, high, bin_label in SIMILARITY_BINS:
                if low <= sim < high:
                    if is_related:
                        stats_by_bin[bin_label]['related'] += 1
                    else:
                        stats_by_bin[bin_label]['not_related'] += 1
                    total_pairs_analyzed += 1
                    break
    
    return {
        'project': project,
        'total_instances': len(project_instances),
        'total_pairs': total_pairs_analyzed,
        'stats_by_bin': stats_by_bin
    }





def create_ratio_heatmap(results: List[Dict]):
    print("\nCreating ratio heatmap...")
    
    valid_results = [r for r in results if r is not None]
    bins = [label for _, _, label in SIMILARITY_BINS]
    
    project_names = []
    ratio_matrix = []
    
    for result in valid_results:
        project = result['project']
        project_short = project.split('/')[-1] if '/' in project else project
        project_names.append(project_short)
        
        stats = result['stats_by_bin']
        related_counts = [stats[label]['related'] for label in bins]
        not_related_counts = [stats[label]['not_related'] for label in bins]
        total_counts = [r + nr for r, nr in zip(related_counts, not_related_counts)]
        related_ratios = [r / t if t > 0 else 0 for r, t in zip(related_counts, total_counts)]
        
        ratio_matrix.append(related_ratios)
    
    overall_stats = {label: {'related': 0, 'not_related': 0} for label in bins}
    for result in valid_results:
        stats = result['stats_by_bin']
        for label in bins:
            overall_stats[label]['related'] += stats[label]['related']
            overall_stats[label]['not_related'] += stats[label]['not_related']
    
    related_counts = [overall_stats[label]['related'] for label in bins]
    not_related_counts = [overall_stats[label]['not_related'] for label in bins]
    total_counts = [r + nr for r, nr in zip(related_counts, not_related_counts)]
    overall_ratios = [r / t if t > 0 else 0 for r, t in zip(related_counts, total_counts)]
    
    project_names.append('ALL PROJECTS')
    ratio_matrix.append(overall_ratios)
    
    ratio_matrix = np.array(ratio_matrix)
    
    fig, ax = plt.subplots(figsize=(14, 5))
    
    im = ax.imshow(ratio_matrix, cmap='YlOrBr', aspect='auto', vmin=0, vmax=1)
    
    ax.set_xticks(np.arange(len(bins)))
    ax.set_yticks(np.arange(len(project_names)))
    ax.set_xticklabels(bins, fontsize=11)
    ax.set_yticklabels(project_names, fontsize=10)
    
    for i, label in enumerate(ax.get_yticklabels()):
        if i == len(project_names) - 1:
            label.set_fontweight('bold')
            label.set_fontsize(11)
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    for i in range(len(project_names)):
        for j in range(len(bins)):
            text_color = 'white' if ratio_matrix[i, j] > 0.6 else 'black'
            fontweight = 'bold' if i == len(project_names) - 1 else 'normal'
            
            if i < len(valid_results):
                result = valid_results[i]
                stats = result['stats_by_bin']
                bin_label = bins[j]
                total = stats[bin_label]['related'] + stats[bin_label]['not_related']
                display_text = '-' if total == 0 else f'{ratio_matrix[i, j]:.2%}'
            elif i == len(project_names) - 1:
                related = overall_stats[bins[j]]['related']
                not_related = overall_stats[bins[j]]['not_related']
                total = related + not_related
                display_text = '-' if total == 0 else f'{ratio_matrix[i, j]:.2%}'
            else:
                display_text = f'{ratio_matrix[i, j]:.2%}'
            
            text = ax.text(j, i, display_text,
                          ha="center", va="center", color=text_color, 
                          fontsize=9, fontweight=fontweight)
    
    last_row_idx = len(project_names) - 1
    for j in range(len(bins)):
        rect = mpatches.Rectangle((j - 0.5, last_row_idx - 0.5), 1, 1,
                                  linewidth=1, edgecolor='black', facecolor='none')
        ax.add_patch(rect)
    
    ax.set_xlabel('Problem Statement Similarity', fontsize=12, fontweight='bold')
    ax.set_ylabel('Project', fontsize=12, fontweight='bold')
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Related Memory Ratio', rotation=270, labelpad=20, fontsize=11)
    
    plt.tight_layout()
    
    output_file = OUTPUT_DIR / "heatmap_all_projects_ratios.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved heatmap: {output_file.name}")
    
    return output_file





def save_summary_statistics(results: List[Dict]):
    print("\nSaving summary statistics...")
    
    valid_results = [r for r in results if r is not None]
    bins = [label for _, _, label in SIMILARITY_BINS]
    
    output_file = OUTPUT_DIR / "similarity_memory_statistics.txt"
    
    with output_file.open('w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("SIMILARITY-MEMORY CORRELATION ANALYSIS\n")
        f.write("=" * 100 + "\n\n")
        
        f.write("This analysis examines the relationship between problem statement similarity\n")
        f.write("and the ratio of related memories across different similarity bins.\n\n")
        
        f.write(f"Total Projects Analyzed: {len(valid_results)}\n\n")
        
        f.write("=" * 100 + "\n")
        f.write("OVERALL STATISTICS BY SIMILARITY BIN\n")
        f.write("=" * 100 + "\n\n")
        
        overall_stats = {label: {'related': 0, 'not_related': 0} for label in bins}
        for result in valid_results:
            stats = result['stats_by_bin']
            for label in bins:
                overall_stats[label]['related'] += stats[label]['related']
                overall_stats[label]['not_related'] += stats[label]['not_related']
        
        f.write(f"{'Similarity Bin':<15} {'Related':>12} {'Not Related':>15} {'Total':>12} {'Related %':>12}\n")
        f.write("-" * 100 + "\n")
        
        for _, _, bin_label in SIMILARITY_BINS:
            related = overall_stats[bin_label]['related']
            not_related = overall_stats[bin_label]['not_related']
            total = related + not_related
            ratio = related / total if total > 0 else 0
            
            f.write(f"{bin_label:<15} {related:>12} {not_related:>15} {total:>12} {ratio:>11.2%}\n")
        
        total_related = sum(s['related'] for s in overall_stats.values())
        total_all = sum(s['related'] + s['not_related'] for s in overall_stats.values())
        overall_avg = total_related / total_all if total_all > 0 else 0
        
        f.write("-" * 100 + "\n")
        f.write(f"{'OVERALL':<15} {total_related:>12} {total_all - total_related:>15} {total_all:>12} {overall_avg:>11.2%}\n")
        
        f.write("\n" + "=" * 100 + "\n")
        f.write("PROJECT-WISE SUMMARY\n")
        f.write("=" * 100 + "\n\n")
        
        f.write(f"{'Project':<40} {'Instances':>12} {'Pairs':>12} {'Avg Related %':>15}\n")
        f.write("-" * 100 + "\n")
        
        for result in valid_results:
            stats = result['stats_by_bin']
            total_related = sum(s['related'] for s in stats.values())
            total_all = sum(s['related'] + s['not_related'] for s in stats.values())
            avg_ratio = total_related / total_all if total_all > 0 else 0
            
            f.write(f"{result['project']:<40} {result['total_instances']:>12} "
                   f"{result['total_pairs']:>12} {avg_ratio:>14.2%}\n")
        
        f.write("\n" + "=" * 100 + "\n")
        f.write("METRIC DESCRIPTIONS:\n")
        f.write("=" * 100 + "\n")
        f.write("  Similarity Bin : Problem statement similarity range\n")
        f.write("  Related        : Number of predecessor-target pairs where predecessor memory was used\n")
        f.write("  Not Related    : Number of predecessor-target pairs where predecessor memory was not used\n")
        f.write("  Total          : Total number of predecessor-target pairs in this similarity bin\n")
        f.write("  Related %      : Percentage of pairs where predecessor memory was used\n")
    
    print(f"  Saved summary statistics: {output_file.name}")


def main():
    print("=" * 80)
    print("SIMILARITY-MEMORY CORRELATION ANALYSIS")
    print("=" * 80)
    print()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    instance_map, related_memories, predecessor_memories, grouped_instances = load_data()
    
    projects = sorted(set(instance_map.values()))
    print(f"\nTotal projects: {len(projects)}")
    print()
    
    results = []
    for project in projects:
        result = analyze_project(project, instance_map, related_memories, 
                                 predecessor_memories, grouped_instances)
        if result:
            results.append(result)
    
    print(f"\nSuccessfully analyzed {len(results)} projects")
    
    create_ratio_heatmap(results)
    save_summary_statistics(results)
    
    print()
    print("=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"  - Figure: heatmap_all_projects_ratios.png")
    print(f"  - Statistics: similarity_memory_statistics.txt")


if __name__ == '__main__':
    main()
