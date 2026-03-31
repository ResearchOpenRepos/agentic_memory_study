#!/usr/bin/env python3
import json
import pickle
import re
from pathlib import Path
from datetime import datetime

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
ID_PATTERN = re.compile(r'^instance_(?P<project>.+)-(?P<commit1>[0-9a-fA-F]+)(?:-v(?P<commit2>[^\s]+))?$')


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_instance_info() -> dict:
    pkl_path = repo_root() / 'memory' / 'instance_git_info.pkl'
    with pkl_path.open('rb') as f:
        return pickle.load(f)


def extract_project(instance_id: str) -> str:
    if not instance_id.startswith('instance_'):
        raise ValueError(f'Unexpected instance_id format: {instance_id}')
    s = instance_id[len('instance_'):]
    n = len(s)
    for i in range(n - 1):
        if s[i] == '-':
            j = i + 1
            k = j
            while k < n and s[k] in '0123456789abcdefABCDEF':
                k += 1
            if k - j >= 8:  # likely a commit id
                return s[:i]
    m = ID_PATTERN.match(instance_id)
    if m:
        return m.group('project')
    raise ValueError(f'Unexpected instance_id format: {instance_id}')


def sort_key(ts):
    # Handle native datetime first
    if isinstance(ts, datetime):
        return (0, ts)
    # Handle string formatted timestamps
    if isinstance(ts, str):
        try:
            return (0, datetime.strptime(ts, TIME_FORMAT))
        except Exception:
            return (1, ts)
    # Fallback: try stringifying unknown types to keep deterministic order
    try:
        s = str(ts)
        return (1, s)
    except Exception:
        return (2, '')


def main():
    data = load_instance_info()
    grouped = {}
    for instance_id, v in data.items():
        ts = v[0]
        project = extract_project(instance_id)
        grouped.setdefault(project, []).append((instance_id, ts))

    def format_ts(ts):
        if isinstance(ts, datetime):
            return ts.strftime(TIME_FORMAT)
        if isinstance(ts, str):
            try:
                # normalize to the expected format
                return datetime.strptime(ts, TIME_FORMAT).strftime(TIME_FORMAT)
            except Exception:
                return ts
        # fallback stringify
        try:
            return str(ts)
        except Exception:
            return ''

    result = {}
    for project, items in grouped.items():
        items_sorted = sorted(items, key=lambda x: sort_key(x[1]))
        result[project] = [[iid, format_ts(ts)] for iid, ts in items_sorted]

    out_path = repo_root() / 'scripts' / 'grouped_instances_by_project.json'
    with out_path.open('w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(str(out_path))

    project_counts = {proj: len(items) for proj, items in result.items()}
    total_cases = sum(project_counts.values())
    print('=== Project Case Count Statistics ===')
    for proj in sorted(project_counts.keys()):
        print(f'{proj}: {project_counts[proj]}')
    print(f'Total cases: {total_cases} | Projects: {len(project_counts)}')


if __name__ == '__main__':
    main()
