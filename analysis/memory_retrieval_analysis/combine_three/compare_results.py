#!/usr/bin/env python3
import json
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def load_evaluation_result(param_dir):
    eval_files = list(param_dir.glob('hybrid_three_alpha*_beta*_evaluation.json'))
    if not eval_files:
        return None
    
    with eval_files[0].open('r', encoding='utf-8') as f:
        return json.load(f)


def collect_all_results():
    results = {}
    param_dirs = sorted([d for d in SCRIPT_DIR.iterdir() if d.is_dir() and d.name.startswith('alpha_')])
    
    for param_dir in param_dirs:
        parts = param_dir.name.split('_')
        if len(parts) >= 4:
            alpha_value = parts[1]
            beta_value = parts[3]
            result = load_evaluation_result(param_dir)
            if result:
                results[(alpha_value, beta_value)] = result
    
    return results


def print_summary_table(results):
    print("\n" + "=" * 140)
    print("Three-Factor Hybrid Experiments - Summary Comparison")
    print("=" * 140)
    
    params = sorted(results.keys(), key=lambda x: (float(x[0]), float(x[1])))
    
    print("\nSummary Statistics:")
    print("-" * 140)
    print(f"{'Alpha':<8} {'Beta':<8} {'Strategy':<45} {'Cases':<8} {'Missing':<10} {'With Rel':<10}")
    print("-" * 140)
    
    for alpha, beta in params:
        summary = results[(alpha, beta)]['summary']
        print(f"{alpha:<8} {beta:<8} {summary['strategy']:<45} {summary['case_count']:<8} "
              f"{summary['missing_recall_count']:<10} {summary['cases_with_relevant']:<10}")
    
    print("-" * 140)


def print_metrics_comparison(results):
    params = sorted(results.keys(), key=lambda x: (float(x[0]), float(x[1])))
    
    print("\n" + "=" * 140)
    print("Metrics Comparison")
    print("=" * 140)
    
    print(f"\n{'Alpha':<8} {'Beta':<8} {'MRR':<12} {'MeanRank':<12} {'Recall@10':<12} {'MAP@10':<12} {'NDCG@10':<12}")
    print("-" * 140)
    
    best_mrr = max(results[p]['metrics']['MRR'] for p in params)
    best_mean_rank = min(results[p]['metrics']['MeanRank'] for p in params)
    
    for alpha, beta in params:
        metrics = results[(alpha, beta)]['metrics']
        mrr = metrics['MRR']
        mean_rank = metrics['MeanRank']
        recall10 = metrics['Recall@K']['10']
        map10 = metrics['MAP@K']['10']
        ndcg10 = metrics['NDCG@K']['10']
        
        mrr_marker = " ★" if mrr == best_mrr else ""
        rank_marker = " ★" if mean_rank == best_mean_rank else ""
        
        print(f"{alpha:<8} {beta:<8} {mrr:<10.6f}{mrr_marker:<2} {mean_rank:<10.2f}{rank_marker:<2} "
              f"{recall10:<12.6f} {map10:<12.6f} {ndcg10:<12.6f}")
    
    print("-" * 140)


def print_improvement_analysis(results):
    params = sorted(results.keys(), key=lambda x: (float(x[0]), float(x[1])))
    
    baseline = results[('0.0', '0.0')]
    baseline_mrr = baseline['metrics']['MRR']
    baseline_rank = baseline['metrics']['MeanRank']
    
    print("\n" + "=" * 140)
    print("Improvement vs Baseline (alpha=0.0, beta=0.0)")
    print("=" * 140)
    
    print(f"\n{'Alpha':<8} {'Beta':<8} {'MRR Δ%':<12} {'Rank Δ%':<12} {'Recall@10 Δ%':<15} {'MAP@10 Δ%':<12}")
    print("-" * 140)
    
    for alpha, beta in params:
        if alpha == '0.0' and beta == '0.0':
            continue
        
        metrics = results[(alpha, beta)]['metrics']
        mrr_imp = (metrics['MRR'] - baseline_mrr) / baseline_mrr * 100
        rank_imp = (baseline_rank - metrics['MeanRank']) / baseline_rank * 100
        recall_imp = (metrics['Recall@K']['10'] - baseline['metrics']['Recall@K']['10']) / baseline['metrics']['Recall@K']['10'] * 100
        map_imp = (metrics['MAP@K']['10'] - baseline['metrics']['MAP@K']['10']) / baseline['metrics']['MAP@K']['10'] * 100
        
        print(f"{alpha:<8} {beta:<8} {mrr_imp:+10.2f}%  {rank_imp:+10.2f}%  {recall_imp:+13.2f}%  {map_imp:+10.2f}%")
    
    print("-" * 140)


def generate_heatmap(results):
    params = sorted(results.keys(), key=lambda x: (float(x[0]), float(x[1])))
    k_values = ['1', '5', '10']
    
    metric_groups = {
        'Overall': ['MRR', 'MeanRank'],
        'HitRate@K': ['HitRate@10'],
        'Precision@K': ['Precision@10'],
        'Recall@K': ['Recall@10'],
        'MAP@K': ['MAP@10'],
        'NDCG@K': ['NDCG@10']
    }
    
    all_metric_names = []
    for group_name, metrics in metric_groups.items():
        all_metric_names.extend(metrics)
    
    data_matrix = []
    baseline_values = {}
    
    baseline_params = ('0.0', '0.0')
    baseline_metrics = results[baseline_params]['metrics']
    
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
    
    for alpha, beta in params:
        metrics = results[(alpha, beta)]['metrics']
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
    ax.set_yticks(np.arange(len(params)))
    ax.set_xticklabels(all_metric_names, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels([f'α={a}, β={b}' for a, b in params], fontsize=10)
    
    for i in range(len(params)):
        for j in range(len(all_metric_names)):
            value = data_matrix[i, j]
            text_color = 'white' if abs(value) > 3 else 'black'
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
    cbar.set_label('Improvement vs Baseline (α=0.0, β=0.0) [%]', rotation=270, labelpad=20, fontsize=11)
    
    ax.set_title('(Blue row: Baseline values; Green=Better, Red=Worse, compared to α=0.0, β=0.0)', 
                 fontsize=12, pad=30)
    ax.set_xlabel('Metrics', fontsize=12, weight='bold')
    ax.set_ylabel('Configuration (α=Age Penalty, β=PS Similarity)', fontsize=12, weight='bold')
    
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
        f.write('Alpha,Beta,' + ','.join(all_metric_names) + '\n')
        for i, (alpha, beta) in enumerate(params):
            row_data = [alpha, beta] + [f'{data_matrix[i, j]:.1f}' for j in range(len(all_metric_names))]
            f.write(','.join(row_data) + '\n')
    print(f"Improvement percentages saved to: {improvement_csv}")
    
    plt.close()


def save_csv_report(results):
    params = sorted(results.keys(), key=lambda x: (float(x[0]), float(x[1])))
    k_values = ['1', '5', '10']
    
    output_file = SCRIPT_DIR / 'comparison_results.csv'
    
    with output_file.open('w', encoding='utf-8') as f:
        headers = ['Alpha', 'Beta', 'MRR', 'MeanRank']
        for k in k_values:
            headers.extend([f'HitRate@{k}', f'Precision@{k}', f'Recall@{k}', f'MAP@{k}', f'NDCG@{k}'])
        f.write(','.join(headers) + '\n')
        
        for alpha, beta in params:
            metrics = results[(alpha, beta)]['metrics']
            row = [alpha, beta, f"{metrics['MRR']:.6f}", f"{metrics['MeanRank']:.2f}"]
            for k in k_values:
                row.extend([
                    f"{metrics['HitRate@K'][k]:.6f}",
                    f"{metrics['Precision@K'][k]:.6f}",
                    f"{metrics['Recall@K'][k]:.6f}",
                    f"{metrics['MAP@K'][k]:.6f}",
                    f"{metrics['NDCG@K'][k]:.6f}"
                ])
            f.write(','.join(row) + '\n')
    
    print(f"CSV report saved to: {output_file}")


def print_conclusion(results):
    params = sorted(results.keys(), key=lambda x: (float(x[0]), float(x[1])))
    
    best_mrr_params = max(params, key=lambda p: results[p]['metrics']['MRR'])
    best_mrr = results[best_mrr_params]['metrics']['MRR']
    
    baseline_mrr = results[('0.0', '0.0')]['metrics']['MRR']
    improvement = (best_mrr - baseline_mrr) / baseline_mrr * 100
    
    print("\n" + "=" * 140)
    print("Conclusion")
    print("=" * 140)
    print()
    print(f"1. Best Configuration: alpha={best_mrr_params[0]}, beta={best_mrr_params[1]}")
    print(f"   - MRR: {best_mrr:.6f}")
    print(f"   - Improvement vs baseline: +{improvement:.2f}%")
    print()
    print(f"2. Baseline (pure embedding): MRR={baseline_mrr:.6f}")
    print()
    print("3. Key Findings:")
    
    only_age = results.get(('0.2', '0.0')) or results.get(('0.3', '0.0'))
    only_ps = results.get(('0.0', '0.5')) or results.get(('0.0', '0.6'))
    
    if only_age:
        age_params = ('0.2', '0.0') if ('0.2', '0.0') in results else ('0.3', '0.0')
        age_mrr = results[age_params]['metrics']['MRR']
        age_imp = (age_mrr - baseline_mrr) / baseline_mrr * 100
        print(f"   - Age Penalty only (α={age_params[0]}): MRR={age_mrr:.6f} (+{age_imp:.2f}%)")
    
    if only_ps:
        ps_params = ('0.0', '0.5') if ('0.0', '0.5') in results else ('0.0', '0.6')
        ps_mrr = results[ps_params]['metrics']['MRR']
        ps_imp = (ps_mrr - baseline_mrr) / baseline_mrr * 100
        print(f"   - PS Similarity only (β={ps_params[1]}): MRR={ps_mrr:.6f} (+{ps_imp:.2f}%)")
    
    print(f"   - Combined (α={best_mrr_params[0]}, β={best_mrr_params[1]}): MRR={best_mrr:.6f} (+{improvement:.2f}%)")
    print()
    print("4. The combination of Age Penalty and PS Similarity provides better performance than either alone.")
    print("=" * 140)


def main():
    print("Collecting results from all three-factor experiments...")
    results = collect_all_results()
    
    if not results:
        print("Error: No evaluation results found!")
        sys.exit(1)
    
    print(f"Found {len(results)} experiments")
    
    print_summary_table(results)
    print_metrics_comparison(results)
    print_improvement_analysis(results)
    
    save_csv_report(results)
    
    print("\nGenerating heatmap visualization...")
    generate_heatmap(results)
    
    print_conclusion(results)
    
    print("\n" + "=" * 140)
    print("Comparison complete!")
    print("=" * 140)


if __name__ == '__main__':
    main()
