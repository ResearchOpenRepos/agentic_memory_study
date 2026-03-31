#!/usr/bin/env python3
"""
Memory Impact Analysis

This script analyzes the impact of memory on task success rates by comparing
two experimental conditions across different step thresholds.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).parent
LOG_DIR_WITH_MEMORY = ROOT / 'coding_agent_task_executions' / 'result_with_memory' / 'log'
LOG_DIR_WITHOUT_MEMORY = ROOT / 'coding_agent_task_executions' / 'result_without_memory_as_baseline' / 'log'


def collect_common_pass_cases(log_dir_with_memory, log_dir_without_memory):
    print("Collecting successful cases from common samples...")
    
    val_dict_with_memory = {}
    val_dict_without_memory = {}
    
    for json_file in log_dir_with_memory.glob('*.json'):
        try:
            with json_file.open('r', encoding='utf-8') as f:
                data = json.load(f)
            if 'result' in data and 'val' in data['result']:
                val_dict_with_memory[json_file.name] = data
        except:
            pass
    
    for json_file in log_dir_without_memory.glob('*.json'):
        try:
            with json_file.open('r', encoding='utf-8') as f:
                data = json.load(f)
            if 'result' in data and 'val' in data['result']:
                val_dict_without_memory[json_file.name] = data
        except:
            pass
    
    common_files = set(val_dict_with_memory.keys()) & set(val_dict_without_memory.keys())
    print(f"  Common files: {len(common_files)}")
    
    pass_cases_with_memory = []
    pass_cases_without_memory = []
    
    for filename in common_files:
        data_with_memory = val_dict_with_memory[filename]
        data_without_memory = val_dict_without_memory[filename]
        
        val_with_memory = data_with_memory['result']['val']
        val_without_memory = data_without_memory['result']['val']
        
        if val_with_memory == 'pass' and 'metrics' in data_with_memory and 'tot_step' in data_with_memory['metrics']:
            tot_step = data_with_memory['metrics']['tot_step']
            pass_cases_with_memory.append({
                'filename': filename,
                'tot_step': tot_step
            })
        
        if val_without_memory == 'pass' and 'metrics' in data_without_memory and 'tot_step' in data_without_memory['metrics']:
            tot_step = data_without_memory['metrics']['tot_step']
            pass_cases_without_memory.append({
                'filename': filename,
                'tot_step': tot_step
            })
    
    print(f"  With Memory successful cases: {len(pass_cases_with_memory)}")
    print(f"  Without Memory successful cases: {len(pass_cases_without_memory)}")
    
    return pass_cases_with_memory, pass_cases_without_memory, len(common_files)


def analyze_step_thresholds(pass_cases_with_memory, pass_cases_without_memory, thresholds):
    results = {}
    
    for threshold in thresholds:
        count_with_memory = sum(1 for case in pass_cases_with_memory if case['tot_step'] <= threshold)
        count_without_memory = sum(1 for case in pass_cases_without_memory if case['tot_step'] <= threshold)
        
        results[threshold] = {
            'with_memory': count_with_memory,
            'without_memory': count_without_memory,
            'difference': count_with_memory - count_without_memory
        }
    
    return results


def create_paper_figure(results, thresholds, total_with_memory, total_without_memory, total_common):
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['font.size'] = 11
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 13), gridspec_kw={'hspace': 0.25})
    
    counts_with_memory = [results[t]['with_memory'] for t in thresholds]
    counts_without_memory = [results[t]['without_memory'] for t in thresholds]
    differences = [results[t]['difference'] for t in thresholds]
    
    x = np.arange(len(thresholds))
    width = 0.6
    
    color_memory = '#2ecc71'
    color_baseline = '#e74c3c'
    
    bar_colors = [color_memory if d >= 0 else color_baseline for d in differences]
    bars = ax1.bar(x, differences, width, color=bar_colors, alpha=0.7, 
                   edgecolor='black', linewidth=1.5)
    
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
    
    line1 = ax1.plot(x, counts_with_memory, marker='o', linewidth=2.5, markersize=8, 
                     label='With Memory', color=color_memory, zorder=10)
    line2 = ax1.plot(x, counts_without_memory, marker='s', linewidth=2.5, markersize=8,
                     label='Without Memory', color=color_baseline, zorder=10)
    
    for i, diff in enumerate(differences):
        if diff != 0:
            va = 'bottom' if diff >= 0 else 'top'
            offset = 1 if diff >= 0 else -1
            ax1.text(i, diff + offset, f'{diff:+d}', ha='center', va=va, 
                    fontsize=10, fontweight='bold', color='black')
    
    for i, (c1, c2) in enumerate(zip(counts_with_memory, counts_without_memory)):
        y_pos = max(c1, c2) + 8
        ax1.text(i, y_pos, f'{c1}/{c2}', ha='center', va='bottom',
                fontsize=9, color='black', fontweight='bold')
    
    peak_idx = differences.index(max(differences))
    ax1.annotate(f'Peak Advantage\n+{differences[peak_idx]} tasks',
                xy=(peak_idx, differences[peak_idx]), xytext=(peak_idx+2.5, differences[peak_idx]+50),
                arrowprops=dict(arrowstyle='->', color='black', lw=2),
                fontsize=11, fontweight='bold', ha='center',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7))
    
    ax1.set_xlabel('Step Threshold', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Number of Successful Tasks', fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'≤{t}' for t in thresholds])
    ax1.legend(loc='upper left', fontsize=11, framealpha=0.9)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    y_max = max(max(counts_with_memory), max(counts_without_memory)) + 40
    y_min = min(min(differences), 0) - 5
    ax1.set_ylim([y_min, y_max])
    
    ax1.text(0.5, -0.15, '(a) Cumulative Success Count by Step Threshold', 
             transform=ax1.transAxes, ha='center', va='top',
             fontsize=14, fontweight='bold')
    
    incremental_with_memory = [counts_with_memory[0]] + [counts_with_memory[i] - counts_with_memory[i-1] for i in range(1, len(counts_with_memory))]
    incremental_without_memory = [counts_without_memory[0]] + [counts_without_memory[i] - counts_without_memory[i-1] for i in range(1, len(counts_without_memory))]
    incremental_diff = [incremental_with_memory[i] - incremental_without_memory[i] for i in range(len(incremental_with_memory))]
    
    bar_colors = [color_memory if d >= 0 else color_baseline for d in incremental_diff]
    bars = ax2.bar(x, incremental_diff, width, color=bar_colors, alpha=0.7, 
                   edgecolor='black', linewidth=1.5)
    
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
    
    line1 = ax2.plot(x, incremental_with_memory, marker='o', linewidth=2.5, markersize=8,
                    label='With Memory', color=color_memory, zorder=10)
    line2 = ax2.plot(x, incremental_without_memory, marker='s', linewidth=2.5, markersize=8,
                    label='Without Memory', color=color_baseline, zorder=10)
    
    for i, diff in enumerate(incremental_diff):
        if diff != 0:
            va = 'bottom' if diff >= 0 else 'top'
            offset = 1 if diff >= 0 else -1
            ax2.text(i, diff + offset, f'{diff:+d}', ha='center', va=va, 
                    fontsize=10, fontweight='bold', color='black')
    
    for i, (inc1, inc2) in enumerate(zip(incremental_with_memory, incremental_without_memory)):
        y_pos = max(inc1, inc2) + 4
        ax2.text(i, y_pos, f'{inc1}/{inc2}', ha='center', va='bottom',
                fontsize=9, color='black', fontweight='bold')
    
    ax2.set_xlabel('Step Range', fontsize=13, fontweight='bold')
    ax2.set_ylabel('New Successful Tasks (Incremental)', fontsize=13, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels([f'≤{thresholds[0]}'] + [f'{thresholds[i-1]+1}-{thresholds[i]}' for i in range(1, len(thresholds))],
                       rotation=45, ha='right')
    ax2.legend(loc='upper left', fontsize=11, framealpha=0.9)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    y_max = max(max(incremental_with_memory), max(incremental_without_memory)) + 10
    y_min = min(min(incremental_diff), 0) - 5
    ax2.set_ylim([y_min, y_max])
    
    ax2.text(0.5, -0.25, '(b) Incremental Success Count by Step Range (New Tasks Solved in Each Range)', 
             transform=ax2.transAxes, ha='center', va='top',
             fontsize=14, fontweight='bold')
    
    output_path = OUTPUT_DIR / 'paper_figure_memory_impact.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Saved figure to: {output_path}")


def save_statistics(results, thresholds, total_with_memory, total_without_memory, total_common):
    """
    Save memory impact statistics to a text file
    """
    print("\nSaving statistics...")
    
    stats_path = OUTPUT_DIR / 'memory_impact_statistics.txt'
    
    with stats_path.open('w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("MEMORY IMPACT ANALYSIS\n")
        f.write("=" * 100 + "\n\n")
        
        f.write("This analysis compares task success rates between two experimental conditions\n")
        f.write("(With Memory vs Without Memory) across different step thresholds.\n\n")
        
        f.write(f"Total Common Cases: {total_common}\n")
        f.write(f"Total Successful Cases (With Memory): {total_with_memory}\n")
        f.write(f"Total Successful Cases (Without Memory): {total_without_memory}\n")
        f.write(f"Overall Advantage: {total_with_memory - total_without_memory:+d} tasks\n\n")
        
        f.write("=" * 100 + "\n")
        f.write("CUMULATIVE SUCCESS COUNT BY STEP THRESHOLD\n")
        f.write("=" * 100 + "\n\n")
        
        f.write(f"{'Threshold':<12} {'With Memory':>15} {'Without Memory':>18} {'Difference':>15}\n")
        f.write("-" * 100 + "\n")
        
        for threshold in thresholds:
            with_mem = results[threshold]['with_memory']
            without_mem = results[threshold]['without_memory']
            diff = results[threshold]['difference']
            f.write(f"{'≤' + str(threshold):<12} {with_mem:>15} {without_mem:>18} {diff:>15}\n")
        
        f.write("\n" + "=" * 100 + "\n")
        f.write("INCREMENTAL SUCCESS COUNT BY STEP RANGE\n")
        f.write("=" * 100 + "\n\n")
        
        counts_with_memory = [results[t]['with_memory'] for t in thresholds]
        counts_without_memory = [results[t]['without_memory'] for t in thresholds]
        
        incremental_with_memory = [counts_with_memory[0]] + [counts_with_memory[i] - counts_with_memory[i-1] for i in range(1, len(counts_with_memory))]
        incremental_without_memory = [counts_without_memory[0]] + [counts_without_memory[i] - counts_without_memory[i-1] for i in range(1, len(counts_without_memory))]
        incremental_diff = [incremental_with_memory[i] - incremental_without_memory[i] for i in range(len(incremental_with_memory))]
        
        f.write(f"{'Step Range':<15} {'With Memory':>15} {'Without Memory':>18} {'Difference':>15}\n")
        f.write("-" * 100 + "\n")
        
        range_labels = [f'≤{thresholds[0]}'] + [f'{thresholds[i-1]+1}-{thresholds[i]}' for i in range(1, len(thresholds))]
        
        for i, range_label in enumerate(range_labels):
            f.write(f"{range_label:<15} {incremental_with_memory[i]:>15} {incremental_without_memory[i]:>18} {incremental_diff[i]:>15}\n")
        
        f.write("\n" + "=" * 100 + "\n")
        f.write("METRIC DESCRIPTIONS:\n")
        f.write("=" * 100 + "\n")
        f.write("  Threshold      : Maximum number of steps allowed\n")
        f.write("  With Memory    : Number of successful tasks with memory mechanism\n")
        f.write("  Without Memory : Number of successful tasks without memory mechanism\n")
        f.write("  Difference     : Advantage of memory mechanism (positive = better with memory)\n")
    
    print(f"Saved statistics to: {stats_path}")


def main():
    print("=" * 80)
    print("MEMORY IMPACT ANALYSIS")
    print("=" * 80)
    print()
    
    thresholds = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200]
    
    pass_cases_with_memory, pass_cases_without_memory, total_common = collect_common_pass_cases(LOG_DIR_WITH_MEMORY, LOG_DIR_WITHOUT_MEMORY)
    
    print("\nAnalyzing step thresholds...")
    results = analyze_step_thresholds(pass_cases_with_memory, pass_cases_without_memory, thresholds)
    
    print("\nGenerating figure...")
    create_paper_figure(results, thresholds, len(pass_cases_with_memory), len(pass_cases_without_memory), total_common)
    
    save_statistics(results, thresholds, len(pass_cases_with_memory), len(pass_cases_without_memory), total_common)
    
    print()
    print("=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"  - Figure: paper_figure_memory_impact.png")
    print(f"  - Statistics: memory_impact_statistics.txt")


if __name__ == '__main__':
    main()
