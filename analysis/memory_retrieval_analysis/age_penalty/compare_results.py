#!/usr/bin/env python3
import json
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from collections import defaultdict

SCRIPT_DIR = Path(__file__).resolve().parent


def load_evaluation_result(alpha_dir):
    eval_files = list(alpha_dir.glob('age_penalty_alpha=*_evaluation.json'))
    if not eval_files:
        return None
    
    with eval_files[0].open('r', encoding='utf-8') as f:
        return json.load(f)


def collect_all_results():
    results = {}
    alpha_dirs = sorted([d for d in SCRIPT_DIR.iterdir() if d.is_dir() and d.name.startswith('alpha_')])
    
    for alpha_dir in alpha_dirs:
        alpha_value = alpha_dir.name.replace('alpha_', '')
        result = load_evaluation_result(alpha_dir)
        if result:
            results[alpha_value] = result
    
    return results


def print_summary_table(results):
    print("\n" + "=" * 140)
    print("Age Penalty Experiments - Summary Comparison")
    print("=" * 140)
    
    alphas = sorted(results.keys(), key=lambda x: float(x))
    
    print("\nSummary Statistics:")
    print("-" * 140)
    print(f"{'Alpha':<8} {'Strategy':<25} {'Cases':<8} {'Missing':<10} {'With Rel':<10} {'Total Rel':<10}")
    print("-" * 140)
    
    for alpha in alphas:
        summary = results[alpha]['summary']
        print(f"{alpha:<8} {summary['strategy']:<25} {summary['case_count']:<8} "
              f"{summary['missing_recall_count']:<10} {summary['cases_with_relevant']:<10} "
              f"{summary['total_relevant_labels']:<10}")
    
    print("-" * 140)


def print_metrics_table(results):
    alphas = sorted(results.keys(), key=lambda x: float(x))
    
    print("\n" + "=" * 140)
    print("Overall Metrics Comparison")
    print("=" * 140)
    
    print(f"\n{'Alpha':<8} {'MRR':<12} {'MeanRank':<12}")
    print("-" * 140)
    
    best_mrr = max(results[a]['metrics']['MRR'] for a in alphas)
    best_mean_rank = min(results[a]['metrics']['MeanRank'] for a in alphas)
    
    for alpha in alphas:
        metrics = results[alpha]['metrics']
        mrr = metrics['MRR']
        mean_rank = metrics['MeanRank']
        
        mrr_marker = " ★" if mrr == best_mrr else ""
        rank_marker = " ★" if mean_rank == best_mean_rank else ""
        
        print(f"{alpha:<8} {mrr:<12.6f}{mrr_marker:<2} {mean_rank:<12.2f}{rank_marker:<2}")
    
    print("-" * 140)


def print_hitrate_table(results):
    alphas = sorted(results.keys(), key=lambda x: float(x))
    k_values = ['1', '5', '10']
    
    print("\n" + "=" * 140)
    print("HitRate@K Comparison")
    print("=" * 140)
    
    print(f"\n{'Alpha':<8} ", end='')
    for k in k_values:
        print(f"{'HitRate@' + k:<15}", end='')
    print()
    print("-" * 140)
    
    best_values = {}
    for k in k_values:
        best_values[k] = max(results[a]['metrics']['HitRate@K'][k] for a in alphas)
    
    for alpha in alphas:
        metrics = results[alpha]['metrics']
        print(f"{alpha:<8} ", end='')
        for k in k_values:
            val = metrics['HitRate@K'][k]
            marker = " ★" if val == best_values[k] else ""
            print(f"{val:<13.6f}{marker:<2}", end='')
        print()
    
    print("-" * 140)


def print_precision_table(results):
    alphas = sorted(results.keys(), key=lambda x: float(x))
    k_values = ['1', '5', '10']
    
    print("\n" + "=" * 140)
    print("Precision@K Comparison")
    print("=" * 140)
    
    print(f"\n{'Alpha':<8} ", end='')
    for k in k_values:
        print(f"{'Precision@' + k:<15}", end='')
    print()
    print("-" * 140)
    
    best_values = {}
    for k in k_values:
        best_values[k] = max(results[a]['metrics']['Precision@K'][k] for a in alphas)
    
    for alpha in alphas:
        metrics = results[alpha]['metrics']
        print(f"{alpha:<8} ", end='')
        for k in k_values:
            val = metrics['Precision@K'][k]
            marker = " ★" if val == best_values[k] else ""
            print(f"{val:<13.6f}{marker:<2}", end='')
        print()
    
    print("-" * 140)


def print_recall_table(results):
    alphas = sorted(results.keys(), key=lambda x: float(x))
    k_values = ['1', '5', '10']
    
    print("\n" + "=" * 140)
    print("Recall@K Comparison")
    print("=" * 140)
    
    print(f"\n{'Alpha':<8} ", end='')
    for k in k_values:
        print(f"{'Recall@' + k:<15}", end='')
    print()
    print("-" * 140)
    
    best_values = {}
    for k in k_values:
        best_values[k] = max(results[a]['metrics']['Recall@K'][k] for a in alphas)
    
    for alpha in alphas:
        metrics = results[alpha]['metrics']
        print(f"{alpha:<8} ", end='')
        for k in k_values:
            val = metrics['Recall@K'][k]
            marker = " ★" if val == best_values[k] else ""
            print(f"{val:<13.6f}{marker:<2}", end='')
        print()
    
    print("-" * 140)


def print_map_table(results):
    alphas = sorted(results.keys(), key=lambda x: float(x))
    k_values = ['1', '5', '10']
    
    print("\n" + "=" * 140)
    print("MAP@K Comparison")
    print("=" * 140)
    
    print(f"\n{'Alpha':<8} ", end='')
    for k in k_values:
        print(f"{'MAP@' + k:<15}", end='')
    print()
    print("-" * 140)
    
    best_values = {}
    for k in k_values:
        best_values[k] = max(results[a]['metrics']['MAP@K'][k] for a in alphas)
    
    for alpha in alphas:
        metrics = results[alpha]['metrics']
        print(f"{alpha:<8} ", end='')
        for k in k_values:
            val = metrics['MAP@K'][k]
            marker = " ★" if val == best_values[k] else ""
            print(f"{val:<13.6f}{marker:<2}", end='')
        print()
    
    print("-" * 140)


def print_ndcg_table(results):
    alphas = sorted(results.keys(), key=lambda x: float(x))
    k_values = ['1', '5', '10']
    
    print("\n" + "=" * 140)
    print("NDCG@K Comparison")
    print("=" * 140)
    
    print(f"\n{'Alpha':<8} ", end='')
    for k in k_values:
        print(f"{'NDCG@' + k:<15}", end='')
    print()
    print("-" * 140)
    
    best_values = {}
    for k in k_values:
        best_values[k] = max(results[a]['metrics']['NDCG@K'][k] for a in alphas)
    
    for alpha in alphas:
        metrics = results[alpha]['metrics']
        print(f"{alpha:<8} ", end='')
        for k in k_values:
            val = metrics['NDCG@K'][k]
            marker = " ★" if val == best_values[k] else ""
            print(f"{val:<13.6f}{marker:<2}", end='')
        print()
    
    print("-" * 140)


def print_best_alpha_summary(results):
    alphas = sorted(results.keys(), key=lambda x: float(x))
    k_values = ['1', '5', '10']
    
    print("\n" + "=" * 140)
    print("Best Alpha for Each Metric")
    print("=" * 140)
    print()
    
    mrr_best = max(alphas, key=lambda a: results[a]['metrics']['MRR'])
    mean_rank_best = min(alphas, key=lambda a: results[a]['metrics']['MeanRank'])
    
    print(f"MRR:        alpha={mrr_best} (value={results[mrr_best]['metrics']['MRR']:.6f})")
    print(f"MeanRank:   alpha={mean_rank_best} (value={results[mean_rank_best]['metrics']['MeanRank']:.2f})")
    print()
    
    for metric_name in ['HitRate@K', 'Precision@K', 'Recall@K', 'MAP@K', 'NDCG@K']:
        print(f"{metric_name}:")
        for k in k_values:
            best_alpha = max(alphas, key=lambda a: results[a]['metrics'][metric_name][k])
            best_value = results[best_alpha]['metrics'][metric_name][k]
            print(f"  @{k}: alpha={best_alpha} (value={best_value:.6f})")
        print()
    
    print("-" * 140)


def save_csv_report(results):
    alphas = sorted(results.keys(), key=lambda x: float(x))
    k_values = ['1', '5', '10']
    
    output_file = SCRIPT_DIR / 'comparison_results.csv'
    
    with output_file.open('w', encoding='utf-8') as f:
        headers = ['Alpha', 'MRR', 'MeanRank']
        for k in k_values:
            headers.extend([f'HitRate@{k}', f'Precision@{k}', f'Recall@{k}', f'MAP@{k}', f'NDCG@{k}'])
        f.write(','.join(headers) + '\n')
        
        for alpha in alphas:
            metrics = results[alpha]['metrics']
            row = [alpha, f"{metrics['MRR']:.6f}", f"{metrics['MeanRank']:.2f}"]
            for k in k_values:
                row.extend([
                    f"{metrics['HitRate@K'][k]:.6f}",
                    f"{metrics['Precision@K'][k]:.6f}",
                    f"{metrics['Recall@K'][k]:.6f}",
                    f"{metrics['MAP@K'][k]:.6f}",
                    f"{metrics['NDCG@K'][k]:.6f}"
                ])
            f.write(','.join(row) + '\n')
    
    print(f"\nCSV report saved to: {output_file}")


def generate_heatmap(results):
    alphas = sorted(results.keys(), key=lambda x: float(x))
    k_values = ['1', '5', '10']
    
    metric_groups = {
        'Overall': ['MRR', 'MeanRank'],
        'HitRate@K': ['HitRate@10'],
        'Precision@K': ['Precision@10'],
        'Recall@K': ['Recall@10'],
        'MAP@K': ['MAP@10'],
        'NDCG@K': ['NDCG@10']
    }
    
    all_metrics = []
    all_metric_names = []
    for group_name, metrics in metric_groups.items():
        all_metric_names.extend(metrics)
    
    data_matrix = []
    baseline_values = {}
    
    baseline_alpha = alphas[0]
    baseline_metrics = results[baseline_alpha]['metrics']
    
    for metric_name in all_metric_names:
        if metric_name == 'MRR':
            baseline_values[metric_name] = baseline_metrics['MRR']
        elif metric_name == 'MeanRank':
            baseline_values[metric_name] = baseline_metrics['MeanRank']
        elif metric_name.startswith('HitRate@'):
            k = metric_name.split('@')[1]
            baseline_values[metric_name] = baseline_metrics['HitRate@K'][k]
        elif metric_name.startswith('Precision@'):
            k = metric_name.split('@')[1]
            baseline_values[metric_name] = baseline_metrics['Precision@K'][k]
        elif metric_name.startswith('Recall@'):
            k = metric_name.split('@')[1]
            baseline_values[metric_name] = baseline_metrics['Recall@K'][k]
        elif metric_name.startswith('MAP@'):
            k = metric_name.split('@')[1]
            baseline_values[metric_name] = baseline_metrics['MAP@K'][k]
        elif metric_name.startswith('NDCG@'):
            k = metric_name.split('@')[1]
            baseline_values[metric_name] = baseline_metrics['NDCG@K'][k]
    
    for alpha in alphas:
        metrics = results[alpha]['metrics']
        row = []
        
        for metric_name in all_metric_names:
            if metric_name == 'MRR':
                current_value = metrics['MRR']
            elif metric_name == 'MeanRank':
                current_value = metrics['MeanRank']
            elif metric_name.startswith('HitRate@'):
                k = metric_name.split('@')[1]
                current_value = metrics['HitRate@K'][k]
            elif metric_name.startswith('Precision@'):
                k = metric_name.split('@')[1]
                current_value = metrics['Precision@K'][k]
            elif metric_name.startswith('Recall@'):
                k = metric_name.split('@')[1]
                current_value = metrics['Recall@K'][k]
            elif metric_name.startswith('MAP@'):
                k = metric_name.split('@')[1]
                current_value = metrics['MAP@K'][k]
            elif metric_name.startswith('NDCG@'):
                k = metric_name.split('@')[1]
                current_value = metrics['NDCG@K'][k]
            
            baseline_value = baseline_values[metric_name]
            
            if metric_name == 'MeanRank':
                improvement = (baseline_value - current_value) / baseline_value * 100
            else:
                if baseline_value == 0:
                    improvement = 0
                else:
                    improvement = (current_value - baseline_value) / baseline_value * 100
            
            row.append(improvement)
        
        data_matrix.append(row)
    
    data_matrix = np.array(data_matrix)
    
    fig, ax = plt.subplots(figsize=(12, 5))
    
    vmin = -10
    vmax = 10
    norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
    
    im = ax.imshow(data_matrix, cmap='RdYlGn', aspect='auto', norm=norm)
    
    ax.set_xticks(np.arange(len(all_metric_names)))
    ax.set_yticks(np.arange(len(alphas)))
    ax.set_xticklabels(all_metric_names, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels([f'α={a}' for a in alphas], fontsize=10)
    
    for i in range(len(alphas)):
        for j in range(len(all_metric_names)):
            value = data_matrix[i, j]
            text_color = 'white' if abs(value) > 2 else 'black'
            text = ax.text(j, i, f'{value:.1f}%', ha='center', va='center',
                          color=text_color, fontsize=9, weight='bold')
    
    baseline_row_y = -0.7
    for j, metric_name in enumerate(all_metric_names):
        baseline_val = baseline_values[metric_name]
        ax.add_patch(plt.Rectangle((j-0.5, baseline_row_y-0.3), 1, 0.6, 
                                   facecolor='lightblue', edgecolor='white', linewidth=1, 
                                   transform=ax.transData, clip_on=False, zorder=10))
        if metric_name == 'MeanRank':
            ax.text(j, baseline_row_y, f'{baseline_val:.1f}', ha='center', va='center',
                   fontsize=9, weight='bold', color='darkblue', zorder=11)
        else:
            ax.text(j, baseline_row_y, f'{baseline_val:.3f}', ha='center', va='center',
                   fontsize=9, weight='bold', color='darkblue', zorder=11)
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Improvement vs Baseline (α=0.0) [%]', rotation=270, labelpad=20, fontsize=11)
    
    ax.set_title('(Blue row: Baseline values; Green=Better, Red=Worse, compared to α=0.0)', 
                 fontsize=12, pad=30)
    ax.set_xlabel('Metrics', fontsize=12, weight='bold')
    ax.set_ylabel('Alpha Values', fontsize=12, weight='bold')
    
    group_boundaries = []
    current_pos = 0
    for group_name, metrics in metric_groups.items():
        group_boundaries.append((current_pos, current_pos + len(metrics) - 1, group_name))
        current_pos += len(metrics)
    
    for start, end, name in group_boundaries:
        if start > 0:
            ax.axvline(x=start - 0.5, color='white', linewidth=2)
    
    plt.tight_layout()
    
    output_file = SCRIPT_DIR / 'comparison_heatmap.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nHeatmap saved to: {output_file}")
    
    improvement_csv = SCRIPT_DIR / 'comparison_improvement.csv'
    with improvement_csv.open('w', encoding='utf-8') as f:
        f.write('Alpha,' + ','.join(all_metric_names) + '\n')
        for i, alpha in enumerate(alphas):
            row_data = [alpha] + [f'{data_matrix[i, j]:.1f}' for j in range(len(all_metric_names))]
            f.write(','.join(row_data) + '\n')
    print(f"Improvement percentages saved to: {improvement_csv}")
    
    plt.close()


def main():
    print("Collecting results from all alpha experiments...")
    results = collect_all_results()
    
    if not results:
        print("Error: No evaluation results found!")
        sys.exit(1)
    
    print(f"Found {len(results)} experiments")
    
    print_summary_table(results)
    print_metrics_table(results)
    print_hitrate_table(results)
    print_precision_table(results)
    print_recall_table(results)
    print_map_table(results)
    print_ndcg_table(results)
    print_best_alpha_summary(results)
    
    save_csv_report(results)
    
    print("\nGenerating heatmap visualization...")
    generate_heatmap(results)
    
    print("\n" + "=" * 140)
    print("Comparison complete!")
    print("=" * 140)


if __name__ == '__main__':
    main()
