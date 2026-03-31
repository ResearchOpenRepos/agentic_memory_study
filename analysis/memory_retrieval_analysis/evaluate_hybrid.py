#!/usr/bin/env python3
import json
import sys
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GROUND_TRUTH_FILE = ROOT / 'analysis' / 'embedding_ranking_result.json'


def precision_recall_at_k(rankings, k, total_relevant):
    if total_relevant == 0:
        return 0.0, 0.0
    hits = sum(1 for r in rankings if r <= k)
    precision = hits / float(k) if k > 0 else 0.0
    recall = hits / float(total_relevant)
    return precision, recall


def average_precision_at_k(rankings, k):
    if not rankings:
        return 0.0
    ranks_sorted = sorted(rankings)
    ap_sum = 0.0
    hits = 0
    for r in ranks_sorted:
        if r <= k:
            hits += 1
            ap_sum += hits / float(r)
    return ap_sum / float(len(rankings))


def reciprocal_rank(rankings):
    if not rankings:
        return 0.0
    best = min(rankings)
    return 1.0 / float(best)


def ndcg_at_k(rankings, k, total_relevant):
    if total_relevant == 0:
        return 0.0
    dcg = 0.0
    for r in rankings:
        if r <= k:
            dcg += 1.0 / math.log2(r + 1)
    ideal_hits = min(total_relevant, k)
    if ideal_hits == 0:
        return 0.0
    idcg = 0.0
    for i in range(1, ideal_hits + 1):
        idcg += 1.0 / math.log2(i + 1)
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def compute_case_metrics(rankings, total_relevant, k_values):
    if total_relevant == 0:
        return {}
    case_metrics = {
        "MRR": reciprocal_rank(rankings),
        "MeanRank": sum(rankings) / float(len(rankings)) if rankings else 0.0,
        "HitRate@K": {},
        "Precision@K": {},
        "Recall@K": {},
        "MAP@K": {},
        "NDCG@K": {},
    }
    for k in k_values:
        p, r = precision_recall_at_k(rankings, k, total_relevant)
        case_metrics["Precision@K"][str(k)] = p
        case_metrics["Recall@K"][str(k)] = r
        case_metrics["MAP@K"][str(k)] = average_precision_at_k(rankings, k)
        case_metrics["NDCG@K"][str(k)] = ndcg_at_k(rankings, k, total_relevant)
        case_metrics["HitRate@K"][str(k)] = 1.0 if any(x <= k for x in rankings) else 0.0
    return case_metrics


def evaluate_age_penalty_strategy(strategy_result_file, strategy_name):
    print(f"Loading ground truth from {GROUND_TRUTH_FILE}...")
    with GROUND_TRUTH_FILE.open('r', encoding='utf-8') as f:
        ground_truth = json.load(f)
    
    print(f"Loading {strategy_name} results from {strategy_result_file}...")
    with strategy_result_file.open('r', encoding='utf-8') as f:
        strategy_results = json.load(f)
    
    gt_cases = {case['instance_id']: case for case in ground_truth['cases']}
    
    strategy_cases_dict = {}
    for project, cases in strategy_results.items():
        for case in cases:
            strategy_cases_dict[case['instance_id']] = case
    
    print(f"\nEvaluating {strategy_name} strategy...")
    
    k_values = [1, 5, 10]
    
    per_k_precision_sum = {k: 0.0 for k in k_values}
    per_k_recall_sum = {k: 0.0 for k in k_values}
    per_k_map_sum = {k: 0.0 for k in k_values}
    per_k_ndcg_sum = {k: 0.0 for k in k_values}
    per_k_hit_count = {k: 0 for k in k_values}
    
    mrr_sum = 0.0
    mean_rank_list = []
    
    case_results = []
    cases_with_relevant = 0
    total_relevant_labels = 0
    valid_case_count = 0
    
    for instance_id, gt_case in gt_cases.items():
        relevant_ids = [int(mid) for mid in gt_case['rankings'].keys()]
        
        if instance_id not in strategy_cases_dict:
            case_results.append({
                'instance_id': instance_id,
                'rankings': {},
                'all_memory_count': 0,
                'metrics': {}
            })
            continue
        
        strategy_case = strategy_cases_dict[instance_id]
        retrieved_ids = strategy_case['rankings']
        
        retrieved_id_to_rank = {mid: i + 1 for i, mid in enumerate(retrieved_ids)}
        rankings = [retrieved_id_to_rank[mid] for mid in relevant_ids if mid in retrieved_id_to_rank]
        
        if len(relevant_ids) > 0:
            cases_with_relevant += 1
            total_relevant_labels += len(relevant_ids)
            valid_case_count += 1
            
            case_metrics = compute_case_metrics(rankings, len(relevant_ids), k_values)
            
            mrr_sum += case_metrics['MRR']
            mean_rank_list.extend(rankings)
            
            for k in k_values:
                p, r = precision_recall_at_k(rankings, k, len(relevant_ids))
                per_k_precision_sum[k] += p
                per_k_recall_sum[k] += r
                per_k_map_sum[k] += average_precision_at_k(rankings, k)
                per_k_ndcg_sum[k] += ndcg_at_k(rankings, k, len(relevant_ids))
                if any(x <= k for x in rankings):
                    per_k_hit_count[k] += 1
        else:
            case_metrics = {}
        
        case_results.append({
            'instance_id': instance_id,
            'rankings': {str(mid): retrieved_id_to_rank[mid] for mid in relevant_ids if mid in retrieved_id_to_rank},
            'all_memory_count': len(retrieved_ids),
            'metrics': case_metrics
        })
    
    metrics = {
        "MRR": 0.0,
        "MeanRank": 0.0,
        "HitRate@K": {},
        "Precision@K": {},
        "Recall@K": {},
        "MAP@K": {},
        "NDCG@K": {},
    }
    
    if valid_case_count > 0:
        metrics["MRR"] = mrr_sum / float(valid_case_count)
    
    if mean_rank_list:
        metrics["MeanRank"] = sum(mean_rank_list) / float(len(mean_rank_list))
    
    for k in k_values:
        if valid_case_count == 0:
            metrics["Precision@K"][str(k)] = 0.0
            metrics["Recall@K"][str(k)] = 0.0
            metrics["MAP@K"][str(k)] = 0.0
            metrics["NDCG@K"][str(k)] = 0.0
            metrics["HitRate@K"][str(k)] = 0.0
        else:
            metrics["Precision@K"][str(k)] = per_k_precision_sum[k] / float(valid_case_count)
            metrics["Recall@K"][str(k)] = per_k_recall_sum[k] / float(valid_case_count)
            metrics["MAP@K"][str(k)] = per_k_map_sum[k] / float(valid_case_count)
            metrics["NDCG@K"][str(k)] = per_k_ndcg_sum[k] / float(valid_case_count)
            metrics["HitRate@K"][str(k)] = per_k_hit_count[k] / float(valid_case_count)
    
    summary = {
        'strategy': strategy_name,
        'case_count': len(case_results),
        'missing_recall_count': 0,
        'cases_with_relevant': cases_with_relevant,
        'total_relevant_labels': total_relevant_labels,
    }
    
    return summary, metrics, case_results


def save_results(summary, metrics, case_results, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    strategy_name = summary['strategy'].lower().replace(' ', '_')
    
    result = {
        'summary': summary,
        'metrics': metrics,
        'cases': case_results
    }
    
    output_file = output_dir / f'{strategy_name}_evaluation.json'
    with output_file.open('w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nSaved evaluation results to {output_file}")
    
    stats_file = output_dir / f'{strategy_name}_evaluation_stats.txt'
    with stats_file.open('w', encoding='utf-8') as f:
        f.write(f"{summary['strategy']} Memory Eviction Evaluation\n")
        f.write("=" * 100 + "\n\n")
        
        f.write("Summary:\n")
        f.write("-" * 100 + "\n")
        f.write(f"Strategy:                {summary['strategy']}\n")
        f.write(f"Evaluated Cases:         {summary['case_count']}\n")
        f.write(f"Missing Recall Count:    {summary['missing_recall_count']}\n")
        f.write(f"Cases with Relevant:     {summary['cases_with_relevant']}\n")
        f.write(f"Total Relevant Labels:   {summary['total_relevant_labels']}\n")
        
        f.write("\n" + "=" * 100 + "\n")
        f.write("Metrics:\n")
        f.write("=" * 100 + "\n\n")
        
        f.write("Overall Metrics:\n")
        f.write("-" * 100 + "\n")
        f.write(f"  MRR:        {metrics['MRR']:.6f}\n")
        f.write(f"  MeanRank:   {metrics['MeanRank']:.6f}\n")
        
        f.write("\nHitRate@K:\n")
        f.write("-" * 100 + "\n")
        for k_val in [1, 3, 5, 10]:
            k_str = str(k_val)
            if k_str in metrics['HitRate@K']:
                f.write(f"  HitRate@{k_val:2d}:  {metrics['HitRate@K'][k_str]:.6f}\n")
        
        f.write("\nPrecision@K:\n")
        f.write("-" * 100 + "\n")
        for k_val in [1, 3, 5, 10]:
            k_str = str(k_val)
            if k_str in metrics['Precision@K']:
                f.write(f"  Precision@{k_val:2d}: {metrics['Precision@K'][k_str]:.6f}\n")
        
        f.write("\nRecall@K:\n")
        f.write("-" * 100 + "\n")
        for k_val in [1, 3, 5, 10]:
            k_str = str(k_val)
            if k_str in metrics['Recall@K']:
                f.write(f"  Recall@{k_val:2d}:    {metrics['Recall@K'][k_str]:.6f}\n")
        
        f.write("\nMAP@K:\n")
        f.write("-" * 100 + "\n")
        for k_val in [1, 3, 5, 10]:
            k_str = str(k_val)
            if k_str in metrics['MAP@K']:
                f.write(f"  MAP@{k_val:2d}:       {metrics['MAP@K'][k_str]:.6f}\n")
        
        f.write("\nNDCG@K:\n")
        f.write("-" * 100 + "\n")
        for k_val in [1, 3, 5, 10]:
            k_str = str(k_val)
            if k_str in metrics['NDCG@K']:
                f.write(f"  NDCG@{k_val:2d}:      {metrics['NDCG@K'][k_str]:.6f}\n")
        
        f.write("\n" + "=" * 100 + "\n")
    
    print(f"Saved statistics to {stats_file}")


def print_summary(summary, metrics):
    print("\n" + "=" * 100)
    print(f"{summary['strategy']} Evaluation Summary")
    print("=" * 100)
    print(f"Strategy: {summary['strategy']}")
    print(f"Evaluated Cases: {summary['case_count']}")
    print(f"Missing Recall Count: {summary['missing_recall_count']}")
    print(f"Cases with Relevant: {summary['cases_with_relevant']}")
    print(f"Total Relevant Labels: {summary['total_relevant_labels']}")
    
    print("\n" + "-" * 100)
    print("Metrics:")
    print("-" * 100)
    
    print(f"MRR:        {metrics['MRR']:.6f}")
    print(f"MeanRank:   {metrics['MeanRank']:.6f}")
    
    print()
    for k in [1, 3, 5, 10]:
        k_str = str(k)
        if k_str in metrics['HitRate@K']:
            print(f"HitRate@{k:2d}:   {metrics['HitRate@K'][k_str]:.6f}")
    
    print()
    for k in [1, 3, 5, 10]:
        k_str = str(k)
        if k_str in metrics['Precision@K']:
            print(f"Precision@{k:2d}: {metrics['Precision@K'][k_str]:.6f}")
    
    print()
    for k in [1, 3, 5, 10]:
        k_str = str(k)
        if k_str in metrics['Recall@K']:
            print(f"Recall@{k:2d}:    {metrics['Recall@K'][k_str]:.6f}")
    
    print()
    for k in [1, 3, 5, 10]:
        k_str = str(k)
        if k_str in metrics['MAP@K']:
            print(f"MAP@{k:2d}:       {metrics['MAP@K'][k_str]:.6f}")
    
    print()
    for k in [1, 3, 5, 10]:
        k_str = str(k)
        if k_str in metrics['NDCG@K']:
            print(f"NDCG@{k:2d}:      {metrics['NDCG@K'][k_str]:.6f}")
    
    print("=" * 100)


def main():
    if len(sys.argv) < 2:
        print("Usage: python evaluate_hybrid.py <strategy_result_file_or_dir> [strategy_name]")
        print("Example 1: python evaluate_hybrid.py age_penalty/alpha_0.5/age_penalty_optimized_alpha0.5.json")
        print("Example 2: python evaluate_hybrid.py age_penalty/alpha_0.5")
        print("Example 3: python evaluate_hybrid.py problem_statement_similarity/beta_0.5")
        sys.exit(1)
    
    input_path = Path(sys.argv[1])
    
    if input_path.is_dir():
        json_files = list(input_path.glob('*.json'))
        json_files = [f for f in json_files if not f.name.endswith('_evaluation.json')]
        
        if not json_files:
            print(f"Error: No result JSON file found in {input_path}")
            sys.exit(1)
        
        strategy_result_file = json_files[0]
        
        if len(sys.argv) > 2:
            strategy_name = sys.argv[2]
        else:
            if 'age_penalty' in strategy_result_file.stem:
                param_value = strategy_result_file.stem.replace('age_penalty_optimized_alpha', '')
                strategy_name = f"Age Penalty Alpha={param_value}"
            elif 'ps_similarity' in strategy_result_file.stem:
                param_value = strategy_result_file.stem.replace('ps_similarity_hybrid_beta', '')
                strategy_name = f"PS Similarity Beta={param_value}"
            else:
                strategy_name = strategy_result_file.stem
        
        output_dir = input_path
    else:
        strategy_result_file = input_path
        if len(sys.argv) > 2:
            strategy_name = sys.argv[2]
        else:
            if 'age_penalty' in strategy_result_file.stem:
                param_value = strategy_result_file.stem.replace('age_penalty_optimized_alpha', '')
                strategy_name = f"Age Penalty Alpha={param_value}"
            elif 'ps_similarity' in strategy_result_file.stem:
                param_value = strategy_result_file.stem.replace('ps_similarity_hybrid_beta', '')
                strategy_name = f"PS Similarity Beta={param_value}"
            else:
                strategy_name = strategy_result_file.stem
        output_dir = strategy_result_file.parent
    
    print("=" * 100)
    print(f"{strategy_name} Memory Eviction Evaluation")
    print("=" * 100)
    
    summary, metrics, case_results = evaluate_age_penalty_strategy(strategy_result_file, strategy_name)
    
    print_summary(summary, metrics)
    
    save_results(summary, metrics, case_results, output_dir)
    
    print("\nEvaluation complete!")


if __name__ == '__main__':
    main()
