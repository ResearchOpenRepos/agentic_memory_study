#!/usr/bin/env python3
import json
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parents[2]
GROUPED_INSTANCES_PATH = ROOT / 'scripts' / 'grouped_instances_by_project.json'
MEMORY_DIR = ROOT / 'memory' / 'memory_bugfix_0109_with_ids'
GROUND_TRUTH_PATH = ROOT / 'analysis' / 'embedding_ranking_result.json'
OUTPUT_DIR = Path(__file__).parent

def load_json(path):
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)

def get_memory_production_count(instance_id):
    """
    Finds the memory file for the instance and returns the number of memories produced.
    Tries _1_memories.json and _2_memories.json suffixes.
    """
    # Try _1 suffix
    p1 = MEMORY_DIR / f"{instance_id}_1_memories.json"
    if p1.exists():
        try:
            data = load_json(p1)
            return len(data)
        except Exception as e:
            print(f"Error reading {p1}: {e}")
            return 0
            
    # Try _2 suffix
    p2 = MEMORY_DIR / f"{instance_id}_2_memories.json"
    if p2.exists():
        try:
            data = load_json(p2)
            return len(data)
        except Exception as e:
            print(f"Error reading {p2}: {e}")
            return 0
            
    # Not found
    # print(f"Warning: Memory file not found for {instance_id}")
    return 0

def main():
    print("Starting benchmark statistics analysis...")
    
    # 1. Load Data
    print(f"Loading grouped instances from {GROUPED_INSTANCES_PATH}...")
    grouped_instances = load_json(GROUPED_INSTANCES_PATH)
    
    print(f"Loading ground truth from {GROUND_TRUTH_PATH}...")
    ground_truth = load_json(GROUND_TRUTH_PATH)
    
    # Build consumption map: instance_id -> count of rankings
    consumption_map = {}
    if 'cases' in ground_truth:
        for case in ground_truth['cases']:
            iid = case.get('instance_id')
            rankings = case.get('rankings', {})
            if iid:
                consumption_map[iid] = len(rankings)
    
    # 2. Process Projects
    stats = []
    
    projects = sorted(grouped_instances.keys())
    print(f"Found {len(projects)} projects.")
    
    # Global totals for summary
    total_tasks_all = 0
    total_prod_all = 0
    total_cons_all = 0
    total_prod_denom_all = 0 # sum(tasks-1)
    total_cons_denom_all = 0 # sum(tasks-1)
    
    for project in projects:
        instances = grouped_instances[project]
        # instances is a list of [instance_id, timestamp]
        
        num_tasks = len(instances)
        if num_tasks == 0:
            continue
            
        prod_count = 0
        cons_count = 0
        
        # Production: Skip the LAST instance
        # Iterate from index 0 to num_tasks - 2
        for i in range(num_tasks - 1):
            iid = instances[i][0]
            count = get_memory_production_count(iid)
            prod_count += count
            
        # Consumption: Skip the FIRST instance
        # Iterate from index 1 to num_tasks - 1
        for i in range(1, num_tasks):
            iid = instances[i][0]
            count = consumption_map.get(iid, 0)
            cons_count += count
            
        # Averages
        # Denominator is num_tasks - 1 for both cases as specified
        denom = num_tasks - 1 if num_tasks > 1 else 1 # Avoid division by zero if only 1 task (though avg implies 0 production/consumption)
        
        if num_tasks <= 1:
             avg_prod = 0.0
             avg_cons = 0.0
        else:
            avg_prod = prod_count / denom
            avg_cons = cons_count / denom
            
        stats.append({
            'project': project,
            'tasks': num_tasks,
            'prod_total': prod_count,
            'prod_avg': avg_prod,
            'cons_total': cons_count,
            'cons_avg': avg_cons
        })
        
        total_tasks_all += num_tasks
        total_prod_all += prod_count
        total_cons_all += cons_count
        if num_tasks > 1:
            total_prod_denom_all += (num_tasks - 1)
            total_cons_denom_all += (num_tasks - 1)

    # 3. Save Results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / 'benchmark_statistics.txt'
    csv_file = OUTPUT_DIR / 'benchmark_statistics.csv'
    
    print(f"Saving results to {output_file}...")
    
    # Text Table
    with output_file.open('w', encoding='utf-8') as f:
        # Header
        # Project | Tasks | Prod Total | Prod Avg | Reuse Total | Reuse Avg
        header = f"{'Project':<40} | {'Tasks':<6} | {'Prod Total':<10} | {'Prod Avg':<8} | {'Reuse Total':<11} | {'Reuse Avg':<9}"
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")
        
        for s in stats:
            line = f"{s['project']:<40} | {s['tasks']:<6} | {s['prod_total']:<10} | {s['prod_avg']:<8.2f} | {s['cons_total']:<11} | {s['cons_avg']:<9.2f}"
            f.write(line + "\n")
            
        f.write("-" * len(header) + "\n")
        
        # Total Summary row
        avg_prod_all = total_prod_all / total_prod_denom_all if total_prod_denom_all > 0 else 0
        avg_cons_all = total_cons_all / total_cons_denom_all if total_cons_denom_all > 0 else 0
        
        line = f"{'TOTAL':<40} | {total_tasks_all:<6} | {total_prod_all:<10} | {avg_prod_all:<8.2f} | {total_cons_all:<11} | {avg_cons_all:<9.2f}"
        f.write(line + "\n")

    # CSV
    with csv_file.open('w', encoding='utf-8') as f:
        f.write("Project,Tasks,Produced_Total,Produced_Avg,Reused_Total,Reused_Avg\n")
        for s in stats:
            f.write(f"{s['project']},{s['tasks']},{s['prod_total']},{s['prod_avg']:.4f},{s['cons_total']},{s['cons_avg']:.4f}\n")
        f.write(f"TOTAL,{total_tasks_all},{total_prod_all},{avg_prod_all:.4f},{total_cons_all},{avg_cons_all:.4f}\n")

    print("Done.")

if __name__ == '__main__':
    main()
