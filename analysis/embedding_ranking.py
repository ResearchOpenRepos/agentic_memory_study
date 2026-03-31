import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_related_files(related_dir: str) -> List[str]:
    files = []
    for name in os.listdir(related_dir):
        if name.endswith("_related.json"):
            files.append(os.path.join(related_dir, name))
    return files


def extract_related_ids(related_obj: Dict[str, Any]) -> List[int]:
    labels = related_obj.get("labels", [])
    ids = []
    for item in labels:
        try:
            if bool(item.get("is_related")):
                ids.append(int(item.get("memory_id")))
        except Exception:
            continue
    return ids


def build_rank_index(recall_list: List[List[Any]]) -> Dict[int, int]:
    index = {}
    for i, triple in enumerate(recall_list):
        try:
            mid = int(triple[0])
            index[mid] = i + 1
        except Exception:
            continue
    return index


def compute_case_metrics(rankings: List[int], total_relevant: int, k_values: List[int]) -> Dict[str, Any]:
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


def case_object(instance_id: str, related_ids: List[int], recall_list: List[List[Any]], k_values: List[int]) -> Dict[str, Any]:
    rank_map = {}
    idx = build_rank_index(recall_list)
    for mid in related_ids:
        rank = idx.get(mid)
        if rank is not None:
            rank_map[mid] = rank
    ranks = list(rank_map.values())
    total_relevant = len(rank_map)
    metrics = compute_case_metrics(ranks, total_relevant, k_values)
    return {
        "instance_id": instance_id,
        "rankings": rank_map,
        "all_memory_count": len(recall_list),
        "metrics": metrics,
    }


def precision_recall_at_k(rankings: List[int], k: int, total_relevant: int) -> Tuple[float, float]:
    if total_relevant == 0:
        return 0.0, 0.0
    hits = sum(1 for r in rankings if r <= k)
    precision = hits / float(k) if k > 0 else 0.0
    recall = hits / float(total_relevant)
    return precision, recall


def average_precision_at_k(rankings: List[int], k: int) -> float:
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


def reciprocal_rank(rankings: List[int]) -> float:
    if not rankings:
        return 0.0
    best = min(rankings)
    return 1.0 / float(best)


def ndcg_at_k(rankings: List[int], k: int, total_relevant: int) -> float:
    if total_relevant == 0:
        return 0.0
    dcg = 0.0
    for r in rankings:
        if r <= k:
            dcg += 1.0 / (log2(r + 1))
    ideal_hits = min(total_relevant, k)
    if ideal_hits == 0:
        return 0.0
    idcg = 0.0
    for i in range(1, ideal_hits + 1):
        idcg += 1.0 / (log2(i + 1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def log2(x: float) -> float:
    import math
    return math.log(x, 2.0)


def compute_metrics(cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    rr_list = []
    mean_ranks = []
    k_values = [1, 5, 10]
    metrics = {
        "MRR": 0.0,
        "MeanRank": 0.0,
        "HitRate@K": {},
        "Precision@K": {},
        "Recall@K": {},
        "MAP@K": {},
        "NDCG@K": {},
    }
    per_k_precision_sum = {k: 0.0 for k in k_values}
    per_k_recall_sum = {k: 0.0 for k in k_values}
    per_k_map_sum = {k: 0.0 for k in k_values}
    per_k_ndcg_sum = {k: 0.0 for k in k_values}
    per_k_hit_count = {k: 0 for k in k_values}
    valid_case_count = 0
    total_relevant_sum = 0
    for c in cases:
        ranks = list(c.get("rankings", {}).values())
        total_relevant = len(c.get("rankings", {}))
        if total_relevant == 0:
            continue
        valid_case_count += 1
        total_relevant_sum += total_relevant
        rr_list.append(reciprocal_rank(ranks))
        mean_ranks.extend(ranks)
        for k in k_values:
            p, r = precision_recall_at_k(ranks, k, total_relevant)
            per_k_precision_sum[k] += p
            per_k_recall_sum[k] += r
            per_k_map_sum[k] += average_precision_at_k(ranks, k)
            per_k_ndcg_sum[k] += ndcg_at_k(ranks, k, total_relevant)
            if any(x <= k for x in ranks):
                per_k_hit_count[k] += 1
    if valid_case_count > 0:
        metrics["MRR"] = sum(rr_list) / float(valid_case_count)
    if mean_ranks:
        metrics["MeanRank"] = sum(mean_ranks) / float(len(mean_ranks))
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
    return metrics


def run(related_dir: str, recall_dir: str, output_path: str) -> Dict[str, Any]:
    files = list_related_files(related_dir)
    k_values = [1, 3, 5, 10]
    cases = []
    missing_recall = []
    for rf in files:
        try:
            related_obj = load_json(rf)
        except Exception:
            continue
        instance_id = related_obj.get("instance_id")
        if not instance_id:
            continue
        related_ids = extract_related_ids(related_obj)
        recall_path = os.path.join(recall_dir, instance_id + ".json")
        if not os.path.exists(recall_path):
            missing_recall.append(instance_id)
            continue
        try:
            recall_list = load_json(recall_path)
            case = case_object(instance_id, related_ids, recall_list, k_values)
            cases.append(case)
        except Exception:
            continue
    metrics = compute_metrics(cases)
    cases_with_relevant = sum(1 for c in cases if len(c.get("rankings", {})) > 0)
    total_relevant_labels = sum(len(c.get("rankings", {})) for c in cases)
    result = {
        "summary": {
            "case_count": len(cases),
            "missing_recall_count": len(missing_recall),
            "cases_with_relevant": cases_with_relevant,
            "total_relevant_labels": total_relevant_labels,
        },
        "metrics": metrics,
        "cases": cases,
    }
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main():
    ROOT = Path(__file__).resolve().parents[1]
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--related_dir", default=str(ROOT / "llm_memory" / "relevant_memories_human_check"))
    parser.add_argument("--recall_dir", default=str(ROOT / "embeddings" / "recall_result"))
    parser.add_argument("--output", default=str(ROOT / "analysis" / "embedding_ranking_result.json"))
    args = parser.parse_args()
    run(args.related_dir, args.recall_dir, args.output)


if __name__ == "__main__":
    main()

