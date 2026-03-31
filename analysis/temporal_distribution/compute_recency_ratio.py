#!/usr/bin/env python3
"""
Recency Ratio Analysis

Computes the Recency Ratio R = M_reuse / M_pred for each project, where:
  M_reuse = median temporal distance (days) between a task and its relevant memories
  M_pred  = median temporal distance (days) between a task and ALL predecessor memories

R << 1 indicates strong recency preference; R ~ 1 indicates no temporal bias.
"""

import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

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


def time_diff_days(ts1_str: str, ts2_str: str) -> float:
    ts1 = parse_timestamp(ts1_str)
    ts2 = parse_timestamp(ts2_str)
    return (ts2 - ts1).total_seconds() / 86400


def get_project_display_name(project_key: str) -> str:
    if '__' in project_key:
        return project_key.split('__')[1]
    return project_key


def build_predecessor_index(predecessor_memories):
    index = {}
    for _proj, instances in predecessor_memories.items():
        for inst in instances:
            iid = inst['instance_id']
            index[iid] = inst['memories']
    return index


def compute_recency_ratio():
    print("Loading data...")
    cases = load_ground_truth()
    predecessor_memories = load_predecessor_memories()
    grouped_data = load_grouped()

    instance_lookup = build_instance_lookup(grouped_data)
    pred_index = build_predecessor_index(predecessor_memories)

    reuse_records = []
    pred_records = []

    print(f"Processing {len(cases)} cases for M_reuse...")
    processed = 0
    skipped = 0

    for case in cases:
        instance_id = case['instance_id']
        rankings = case.get('rankings', {})

        if not rankings:
            continue

        if instance_id not in instance_lookup:
            skipped += 1
            continue

        current_info = instance_lookup[instance_id]
        current_project = current_info['project']
        current_ts = current_info['timestamp']
        project_name = get_project_display_name(current_project)

        memories = pred_index.get(instance_id, [])
        if not memories:
            skipped += 1
            continue

        relevant_ids = set(int(mid) for mid in rankings.keys())

        for mem in memories:
            source_iid = mem.get('source_iid')
            if not source_iid or source_iid not in instance_lookup:
                continue

            if mem['memory_id'] in relevant_ids:
                source_ts = instance_lookup[source_iid]['timestamp']
                diff = time_diff_days(source_ts, current_ts)
                reuse_records.append({
                    'project': project_name,
                    'instance_id': instance_id,
                    'diff_days': diff,
                })

        processed += 1

    print(f"  Processed: {processed}, Skipped: {skipped}")

    print("Computing M_pred from all predecessor task pairs...")
    for project_key, inst_list in grouped_data.items():
        pname = get_project_display_name(project_key)
        for idx in range(1, len(inst_list)):
            target_iid, target_ts = inst_list[idx]
            for j in range(idx):
                pred_iid, pred_ts = inst_list[j]
                diff = time_diff_days(pred_ts, target_ts)
                pred_records.append({
                    'project': pname,
                    'instance_id': target_iid,
                    'diff_days': diff,
                })

    print(f"  M_reuse pairs: {len(reuse_records)}, M_pred pairs: {len(pred_records)}")

    df_reuse = pd.DataFrame(reuse_records)
    df_pred = pd.DataFrame(pred_records)

    return df_reuse, df_pred


def compute_project_ratios(df_reuse: pd.DataFrame, df_pred: pd.DataFrame) -> pd.DataFrame:
    m_reuse = df_reuse.groupby('project')['diff_days'].median()
    m_pred = df_pred.groupby('project')['diff_days'].median()

    projects = sorted(set(m_reuse.index) & set(m_pred.index))

    rows = []
    for proj in projects:
        mr = m_reuse[proj]
        mp = m_pred[proj]
        r = mr / mp if mp != 0 else np.nan
        rows.append({
            'Project': proj,
            'M_reuse': mr,
            'M_pred': mp,
            'R': r,
        })

    overall_mr = np.mean([m_reuse[p] for p in projects])
    overall_mp = np.mean([m_pred[p] for p in projects])
    overall_r = overall_mr / overall_mp if overall_mp != 0 else np.nan
    rows.append({
        'Project': 'Avg',
        'M_reuse': overall_mr,
        'M_pred': overall_mp,
        'R': overall_r,
    })

    return pd.DataFrame(rows)


def save_results(result_df: pd.DataFrame):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / 'recency_ratio_statistics.txt'

    col_widths = {
        'Project': max(max(len(str(v)) for v in result_df['Project']), len('Project')) + 2,
        'M_reuse': 12,
        'M_pred': 12,
        'R': 10,
    }

    header = (
        f"{'Project':<{col_widths['Project']}}"
        f"{'M_reuse':>{col_widths['M_reuse']}}"
        f"{'M_pred':>{col_widths['M_pred']}}"
        f"{'R':>{col_widths['R']}}"
    )
    sep = '-' * len(header)

    lines = []
    lines.append('=' * len(header))
    lines.append('RECENCY RATIO ANALYSIS (R = M_reuse / M_pred)')
    lines.append('=' * len(header))
    lines.append('')
    lines.append('M_reuse : median temporal distance (days) between task and relevant memories')
    lines.append('M_pred  : median temporal distance (days) between task and ALL predecessor memories')
    lines.append('R       : recency ratio (R << 1 = strong recency preference, R ~ 1 = no bias)')
    lines.append('')
    lines.append(header)
    lines.append(sep)

    for _, row in result_df.iterrows():
        proj = row['Project']
        mr = row['M_reuse']
        mp = row['M_pred']
        r = row['R']

        if proj == 'Avg':
            lines.append(sep)

        line = (
            f"{proj:<{col_widths['Project']}}"
            f"{mr:>{col_widths['M_reuse']}.1f}"
            f"{mp:>{col_widths['M_pred']}.1f}"
            f"{r:>{col_widths['R']}.3f}"
        )
        lines.append(line)

    lines.append('=' * len(header))

    content = '\n'.join(lines) + '\n'

    with output_path.open('w', encoding='utf-8') as f:
        f.write(content)

    print(f"\nSaved results to: {output_path}")
    print()
    print(content)


def main():
    print('=' * 60)
    print('RECENCY RATIO ANALYSIS')
    print('=' * 60)
    print()

    df_reuse, df_pred = compute_recency_ratio()

    if df_reuse.empty or df_pred.empty:
        print("No data found!")
        return

    result_df = compute_project_ratios(df_reuse, df_pred)
    save_results(result_df)

    print('=' * 60)
    print('ANALYSIS COMPLETE')
    print('=' * 60)


if __name__ == '__main__':
    main()
