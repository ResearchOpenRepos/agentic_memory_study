#!/usr/bin/env python3
"""
Comprehensive Memory Category Analysis (Dual-Axis Version).

This script analyzes memory categories and generates a combined visualization:
- Left Axis (Bars): Total Generated Count vs. Used Count
- Right Axis (Line): Utilization Rate (%)
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter

# --- Configuration & Path Setup ---
ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).parent

FINAL_RESULTS = ROOT / 'llm_memory' / 'memory_tags' / 'final_results' / 'all_projects_final.json'
RELATED_MEMORIES = ROOT / 'scripts' / 'related_memories_extracted.json'
INSTANCE_MAP = ROOT / 'memory' / 'instance_to_project_map.json'

CATEGORY_NAMES = {
    1: 'API Contract & Interface',
    2: 'Implementation Pattern',
    3: 'Architectural Rule',
    4: 'Data Flow & State Management',
    5: 'Error Handling & Edge Case',
    6: 'Test Strategy',
    7: 'Domain Logic',
    8: 'Integration Point',
    9: 'UI/UX Convention',
    10: 'Performance & Optimization',
    11: 'Others'
}

CATEGORY_ABBREVIATIONS = {
    1: 'API Contract & Intf.',
    2: 'Impl. Pattern',
    3: 'Arch. Rule',
    4: 'Data Flow & State Mgmt.',
    5: 'Error Handling & Edge Case',
    6: 'Test Strategy',
    7: 'Domain Logic',
    8: 'Integration Point',
    9: 'UI/UX Convention',
    10: 'Perf. & Optimization',
    11: 'Others'
}

# --- Data Loading ---

def load_data():
    """Load all necessary data files."""
    print("Loading data files...")
    
    if not FINAL_RESULTS.exists():
        raise FileNotFoundError(f"Final results file not found: {FINAL_RESULTS}")
    if not RELATED_MEMORIES.exists():
        raise FileNotFoundError(f"Related memories file not found: {RELATED_MEMORIES}")
    if not INSTANCE_MAP.exists():
        raise FileNotFoundError(f"Instance map file not found: {INSTANCE_MAP}")

    final_results = json.loads(FINAL_RESULTS.read_text(encoding='utf-8'))
    related_memories = json.loads(RELATED_MEMORIES.read_text(encoding='utf-8'))
    instance_map = json.loads(INSTANCE_MAP.read_text(encoding='utf-8'))
    
    return final_results, related_memories, instance_map

def build_memory_category_map(final_results):
    """Build a mapping from (project, memory_id) to category."""
    memory_category_map = {}
    for project, proj_data in final_results.items():
        for label in proj_data['labels']:
            memory_id = label['memory_id']
            category = label['category']
            if category == -1:
                category = 11
            memory_category_map[(project, memory_id)] = category
    return memory_category_map

# --- Analysis Logic ---

def perform_analysis(final_results, related_memories, instance_map, memory_category_map):
    """Compute metrics for each category."""
    category_generated_count = Counter()
    category_used_set = defaultdict(set)
    
    # 1. Generated Counts
    for project, proj_data in final_results.items():
        for label in proj_data['labels']:
            category = label['category']
            if category == -1:
                category = 11
            category_generated_count[category] += 1
            
    # 2. Used Memories
    for instance_id, used_memories in related_memories.items():
        if instance_id not in instance_map:
            continue
        project = instance_map[instance_id]
        used_memory_ids = set(mem['memory_id'] for mem in used_memories)
        
        for memory_id in used_memory_ids:
            key = (project, memory_id)
            if key in memory_category_map:
                category = memory_category_map[key]
                category_used_set[category].add(key)
    
    category_used_count = {cat: len(used_set) for cat, used_set in category_used_set.items()}
    
    stats = {}
    categories = sorted(CATEGORY_NAMES.keys())
    
    for cat in categories:
        gen_count = category_generated_count.get(cat, 0)
        used_count = category_used_count.get(cat, 0)
        util_rate = (used_count / gen_count * 100) if gen_count > 0 else 0.0
        
        stats[cat] = {
            'name': CATEGORY_NAMES[cat],
            'generated_count': gen_count,
            'used_count': used_count,
            'utilization_rate': util_rate
        }
        
    return stats

# --- Visualization ---

def plot_dual_axis_metrics(stats):
    """
    Create a dual-axis plot:
    - Bars: Generated and Used counts
    - Line: Utilization Rate
    """
    categories = sorted(stats.keys())
    names = [f"{c}. {CATEGORY_ABBREVIATIONS[c]}" for c in categories]
    
    gen_counts = [stats[c]['generated_count'] for c in categories]
    used_counts = [stats[c]['used_count'] for c in categories]
    util_rates = [stats[c]['utilization_rate'] for c in categories]
    
    fig, ax1 = plt.subplots(figsize=(16, 5.5))
    
    x = np.arange(len(categories))
    width = 0.28
    
    # --- Left Axis: Bars (Counts) ---
    bars1 = ax1.bar(x - width/2, gen_counts, width, label='Total Generated', 
                    color='#a8d5e2', edgecolor='white', linewidth=1)
    bars2 = ax1.bar(x + width/2, used_counts, width, label='Used at least once', 
                    color='#4e79a7', edgecolor='white', linewidth=1)
    
    ax1.set_xlabel('Memory Category', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Number of Memories', fontsize=12, fontweight='bold', color='#4e79a7')
    ax1.tick_params(axis='y', labelcolor='#4e79a7')
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=30, ha='right', fontsize=10)
    
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom', fontsize=8, color='#555')
    
    for bar in bars2:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom', fontsize=8, color='#555')

    # --- Right Axis: Line (Utilization Rate) ---
    ax2 = ax1.twinx()
    
    line = ax2.plot(x, util_rates, color='#e15759', marker='o', linewidth=2.5, 
                    markersize=8, label='Utilization Rate (%)')
    
    ax2.set_ylabel('Utilization Rate (%)', fontsize=12, fontweight='bold', color='#e15759')
    ax2.tick_params(axis='y', labelcolor='#e15759')
    ax2.set_ylim(0, max(util_rates) * 1.2)
    
    for i, rate in enumerate(util_rates):
        ax2.annotate(f'{rate:.1f}%',
                     xy=(x[i], rate),
                     xytext=(0, 10),
                     textcoords="offset points",
                     ha='center', va='bottom', 
                     fontsize=9, fontweight='bold', color='#e15759',
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))

    # --- Legend ---
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper right', 
               ncol=1, fontsize=10, frameon=True, fancybox=True, shadow=True)
    
    ax1.grid(axis='y', alpha=0.2, linestyle='--')
    
    plt.tight_layout()
    
    output_path = OUTPUT_DIR / 'memory_stats_dual_axis.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Chart saved to: {output_path}")
    plt.close()

# --- Reporting ---

def save_report(stats):
    """Save a text report."""
    output_path = OUTPUT_DIR / 'memory_stats_summary.txt'
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("="*90 + "\n")
        f.write("MEMORY CATEGORY ANALYSIS (GENERATION VS UTILIZATION)\n")
        f.write("="*90 + "\n\n")
        
        headers = ["ID", "Category Name", "Generated", "Used", "Util Rate %"]
        f.write(f"{headers[0]:<4} {headers[1]:<35} {headers[2]:>10} {headers[3]:>10} {headers[4]:>15}\n")
        f.write("-" * 90 + "\n")
        
        for cat in sorted(stats.keys()):
            s = stats[cat]
            f.write(f"{cat:<4d} {s['name']:<35} "
                    f"{s['generated_count']:10d} {s['used_count']:10d} {s['utilization_rate']:14.1f}%\n")
            
    print(f"Report saved to: {output_path}")

# --- Main ---

def main():
    print("Starting Dual-Axis Analysis...")
    try:
        final_results, related_memories, instance_map = load_data()
        memory_category_map = build_memory_category_map(final_results)
        stats = perform_analysis(final_results, related_memories, instance_map, memory_category_map)
        
        plot_dual_axis_metrics(stats)
        save_report(stats)
        
        print("\nAnalysis completed successfully.")
        
    except Exception as e:
        print(f"\nError occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
