#!/usr/bin/env python3
"""
Temporal Distribution Analysis

This script analyzes the temporal distribution of memory reuse,
measuring the time difference (in days) between when a memory was
created and when it was reused in subsequent cases.
"""

import json
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import numpy as np
import pandas as pd

sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans', 'Bitstream Vera Sans', 'sans-serif']

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).parent
GROUND_TRUTH_PATH = ROOT / 'analysis' / 'embedding_ranking_result.json'
PREDECESSOR_MEMORIES_PATH = ROOT / 'scripts' / 'predecessor_memories_by_project_with_iid.json'
GROUPED_PATH = ROOT / 'scripts' / 'grouped_instances_by_project.json'

def load_ground_truth():
    with GROUND_TRUTH_PATH.open('r', encoding='utf-8') as f:
        data = json.load(f)
    return data['cases']

def load_predecessor_memories():
    with PREDECESSOR_MEMORIES_PATH.open('r', encoding='utf-8') as f:
        return json.load(f)

def load_grouped():
    with GROUPED_PATH.open('r', encoding='utf-8') as f:
        return json.load(f)

def build_instance_lookup(grouped_data):
    lookup = {}
    for project, instances in grouped_data.items():
        for iid, timestamp in instances:
            lookup[iid] = {
                'project': project,
                'timestamp': timestamp
            }
    return lookup

def parse_timestamp(ts_str: str) -> datetime:
    return datetime.strptime(ts_str, '%Y-%m-%d %H:%M:%S')

def calculate_time_diff_days(ts1_str: str, ts2_str: str) -> float:
    ts1 = parse_timestamp(ts1_str)
    ts2 = parse_timestamp(ts2_str)
    return (ts2 - ts1).total_seconds() / 86400

def get_project_display_name(project_key):
    if '__' in project_key:
        return project_key.split('__')[1]
    return project_key

def analyze_temporal_distribution():
    print("Loading data...")
    cases = load_ground_truth()
    predecessor_memories = load_predecessor_memories()
    grouped_data = load_grouped()
    
    instance_lookup = build_instance_lookup(grouped_data)
    
    all_data = []
    
    print(f"Processing {len(cases)} cases...")
    processed_count = 0
    skipped_count = 0
    
    for case in cases:
        instance_id = case['instance_id']
        rankings = case.get('rankings', {})
        
        if not rankings:
            continue
        
        if instance_id not in instance_lookup:
            skipped_count += 1
            continue
        
        current_info = instance_lookup[instance_id]
        current_project = current_info['project']
        current_timestamp = current_info['timestamp']
        
        project_memories = None
        for proj, instances in predecessor_memories.items():
            for inst in instances:
                if inst['instance_id'] == instance_id:
                    project_memories = inst['memories']
                    break
            if project_memories is not None:
                break

        if project_memories is None:
            skipped_count += 1
            continue
        
        memory_dict = {m['memory_id']: m for m in project_memories}
        
        for memory_id_str in rankings.keys():
            memory_id = int(memory_id_str)
            
            if memory_id not in memory_dict:
                continue
            
            memory = memory_dict[memory_id]
            source_iid = memory.get('source_iid')
            
            if not source_iid or source_iid not in instance_lookup:
                continue
            
            source_info = instance_lookup[source_iid]
            source_timestamp = source_info['timestamp']
            
            time_diff_days = calculate_time_diff_days(source_timestamp, current_timestamp)
            
            all_data.append({
                'Project': get_project_display_name(current_project),
                'Time Difference (Days)': time_diff_days,
                'Source IID': source_iid,
                'Target IID': instance_id
            })
        
        processed_count += 1
    
    print(f"Processed: {processed_count}, Skipped: {skipped_count}")
    return pd.DataFrame(all_data)

def plot_advanced_distribution(df):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    median_days = df['Time Difference (Days)'].median()
    mean_days = df['Time Difference (Days)'].mean()
    total_pairs = len(df)
    
    project_order = df.groupby('Project')['Time Difference (Days)'].median().sort_values(ascending=False).index
    
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1, 1.5], hspace=0.35)
    
    ax0 = plt.subplot(gs[0])
    
    max_val = df['Time Difference (Days)'].max()
    bin_width = 100
    num_bins = int(np.ceil(max_val / bin_width))
    bins = np.arange(0, (num_bins + 1) * bin_width, bin_width)
    
    hist_result = ax0.hist(df['Time Difference (Days)'], bins=bins, color='steelblue', alpha=0.6, edgecolor='white', linewidth=0.5)
    
    counts, bin_edges, patches = hist_result
    for count, patch in zip(counts, patches):
        if count > 0:
            height = patch.get_height()
            ax0.text(patch.get_x() + patch.get_width()/2., height,
                    f'{int(count)}',
                    ha='center', va='bottom', fontsize=7, color='black')
    
    ax0.axvline(median_days, color='darkred', linestyle='--', alpha=0.8, label=f'Median: {median_days:.1f}d')
    ax0.axvline(mean_days, color='darkgreen', linestyle='-', alpha=0.8, label=f'Mean: {mean_days:.1f}d')
    
    ax0.set_xlabel('Time Difference (Days)')
    ax0.set_ylabel('Count')
    ax0.legend(loc='center right', framealpha=0.9)
    
    stats_text = (f"Total Memory Pairs: {total_pairs}")
    ax0.text(0.95, 0.95, stats_text, transform=ax0.transAxes, 
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax0.text(0.5, -0.22, '(a) Overall Temporal Distribution of Memory Reuse', 
             transform=ax0.transAxes, ha='center', va='top',
             fontsize=14, fontweight='bold')

    ax1 = plt.subplot(gs[1])
    
    sns.boxplot(data=df, x='Time Difference (Days)', y='Project', order=project_order,
                ax=ax1, hue='Project', palette="Pastel1", legend=False, 
                fliersize=0, width=0.5, linewidth=1.5)
    
    max_values = df.groupby('Project')['Time Difference (Days)'].max()
    
    project_to_y = {proj: i for i, proj in enumerate(project_order)}
    
    for project in project_order:
        max_val = max_values[project]
        y_pos = project_to_y[project]
        ax1.scatter(max_val, y_pos, s=50, color='#FFA8A8', alpha=0.8, 
                   edgecolors='#E57373', linewidths=1.5, zorder=10, marker='D')
        
        ax1.text(max_val, y_pos - 0.55, f'{max_val:.0f}d', 
                ha='center', va='top', fontsize=8, color='#E57373', 
                fontweight='bold', zorder=11)
    
    ax1.set_xlabel('Time Difference (Days)')
    ax1.set_ylabel('Project')
    
    max_time_diff = df['Time Difference (Days)'].max()
    ax1.set_xlim(left=-max_time_diff*0.02, right=max_time_diff * 1.05)
    
    ax1.axvline(0, color='black', linestyle='-', linewidth=1.5, alpha=0.5, zorder=0)
    
    medians = df.groupby('Project')['Time Difference (Days)'].median()
    counts = df['Project'].value_counts()
    
    for i, project in enumerate(project_order):
        med = medians[project]
        count = counts[project]
        ax1.text(ax1.get_xlim()[1]*1.01, i, f"Med: {med:.1f}d\n(n={count})", 
                 va='center', fontsize=9)

    ax1.text(0.5, -0.15, '(b) Temporal Distribution by Project (Sorted by Median)', 
             transform=ax1.transAxes, ha='center', va='top',
             fontsize=14, fontweight='bold')

    plt.tight_layout()
    
    output_path = OUTPUT_DIR / 'advanced_temporal_distribution.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved plot to: {output_path}")

def save_statistics(df):
    """
    Save temporal distribution statistics to a text file
    """
    print("\nSaving statistics...")
    
    stats_path = OUTPUT_DIR / 'temporal_distribution_statistics.txt'
    
    median_days = df['Time Difference (Days)'].median()
    mean_days = df['Time Difference (Days)'].mean()
    std_days = df['Time Difference (Days)'].std()
    min_days = df['Time Difference (Days)'].min()
    max_days = df['Time Difference (Days)'].max()
    total_pairs = len(df)
    
    project_order = df.groupby('Project')['Time Difference (Days)'].median().sort_values(ascending=False).index
    
    with stats_path.open('w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("TEMPORAL DISTRIBUTION ANALYSIS\n")
        f.write("=" * 100 + "\n\n")
        
        f.write("This analysis examines the temporal distribution of memory reuse,\n")
        f.write("measuring the time difference (in days) between when a memory was\n")
        f.write("created and when it was reused in subsequent cases.\n\n")
        
        f.write("=" * 100 + "\n")
        f.write("OVERALL STATISTICS\n")
        f.write("=" * 100 + "\n\n")
        
        f.write(f"Total Memory Pairs: {total_pairs:,}\n")
        f.write(f"Median Time Difference: {median_days:.1f} days\n")
        f.write(f"Mean Time Difference: {mean_days:.1f} days\n")
        f.write(f"Standard Deviation: {std_days:.1f} days\n")
        f.write(f"Minimum Time Difference: {min_days:.1f} days\n")
        f.write(f"Maximum Time Difference: {max_days:.1f} days\n")
        
        f.write("\n" + "=" * 100 + "\n")
        f.write("PROJECT-WISE STATISTICS (SORTED BY MEDIAN)\n")
        f.write("=" * 100 + "\n\n")
        
        f.write(f"{'Project':<30} {'Count':>10} {'Median':>10} {'Mean':>10} {'Min':>10} {'Max':>10}\n")
        f.write("-" * 100 + "\n")
        
        for project in project_order:
            project_df = df[df['Project'] == project]
            count = len(project_df)
            median = project_df['Time Difference (Days)'].median()
            mean = project_df['Time Difference (Days)'].mean()
            min_val = project_df['Time Difference (Days)'].min()
            max_val = project_df['Time Difference (Days)'].max()
            
            f.write(f"{project:<30} {count:>10} {median:>10.1f} {mean:>10.1f} {min_val:>10.1f} {max_val:>10.1f}\n")
        
        f.write("\n" + "=" * 100 + "\n")
        f.write("METRIC DESCRIPTIONS:\n")
        f.write("=" * 100 + "\n")
        f.write("  Count  : Number of memory reuse pairs for this project\n")
        f.write("  Median : Median time difference (days) between memory creation and reuse\n")
        f.write("  Mean   : Average time difference (days) between memory creation and reuse\n")
        f.write("  Min    : Minimum time difference (days) observed\n")
        f.write("  Max    : Maximum time difference (days) observed\n")
    
    print(f"Saved statistics to: {stats_path}")


def main():
    print("=" * 80)
    print("TEMPORAL DISTRIBUTION ANALYSIS")
    print("=" * 80)
    print()
    
    df = analyze_temporal_distribution()
    
    if df.empty:
        print("No data found!")
        return
        
    print(f"\nCollected {len(df)} data points across {df['Project'].nunique()} projects.")
    
    print("\nGenerating plots...")
    plot_advanced_distribution(df)
    
    save_statistics(df)
    
    csv_path = OUTPUT_DIR / 'temporal_data.csv'
    df.to_csv(csv_path, index=False)
    print(f"Saved raw data to: {csv_path}")
    
    print()
    print("=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"  - Figure: advanced_temporal_distribution.png")
    print(f"  - Statistics: temporal_distribution_statistics.txt")
    print(f"  - Data: temporal_data.csv")

if __name__ == '__main__':
    main()
