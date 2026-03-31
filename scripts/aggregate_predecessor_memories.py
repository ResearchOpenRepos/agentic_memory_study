#!/usr/bin/env python3
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPED_PATH = ROOT / 'scripts' / 'grouped_instances_by_project.json'
MEMORY_DIR = ROOT / 'memory' / 'memory_bugfix_0109'
OUTPUT_PATH = ROOT / 'scripts' / 'predecessor_memories_by_project.json'

WITH_IID_INFO = True


def load_grouped():
    data = json.load(GROUPED_PATH.open('r', encoding='utf-8'))
    # grouped format: project -> [[instance_id, timestamp], ...]
    return data


def load_memories_for_instance(instance_id: str):
    """Load memories for a given instance.
    Prefer attempt-2 if present, otherwise attempt-1. If neither exists, exit.
    """
    candidates = [
        MEMORY_DIR / f"{instance_id}_2_memories.json",
        MEMORY_DIR / f"{instance_id}_1_memories.json",
    ]
    fpath = None
    for p in candidates:
        if p.exists():
            fpath = p
            break

    if fpath is None:
        print(f"[ERROR] Memory file not found for instance: {instance_id}. Expected one of: {', '.join(str(p.name) for p in candidates)}")
        sys.exit(1)

    try:
        data = json.load(fpath.open('r', encoding='utf-8'))
        # Normalize to a list of memory dicts
        mems = []
        if isinstance(data, list):
            mems = [m for m in data if isinstance(m, dict)]
        elif isinstance(data, dict):
            for v in data.values():
                if isinstance(v, list):
                    mems = [m for m in v if isinstance(m, dict)]
                    break
        # Assign per-case inner id (1-based) and ensure key order: memory_id, title, content, others
        return [format_memory(m, idx) for idx, m in enumerate(mems, start=1)]
    except Exception as e:
        print(f"[ERROR] Failed to read/parse memory file: {fpath} for instance {instance_id}: {e}")
        sys.exit(1)


def aggregate_for_project(instances_with_ts):
    # instances_with_ts: [[instance_id, ts], ...] strictly sorted by ts asc
    aggregated = []
    prefix_memories = []
    for iid, _ts in instances_with_ts:
        # collect predecessor memories snapshot and reindex memory_id from 1..N for this case
        mem_snapshot = []
        for idx, m in enumerate(prefix_memories, start=1):
            if isinstance(m, dict):
                mem_snapshot.append(format_memory(m, idx))
        aggregated.append({
            'instance_id': iid,
            'memories': mem_snapshot
        })
        # then append current instance's memories into prefix
        cur = load_memories_for_instance(iid)
        if cur:
            # tag each memory with its source instance_id before extending
            for mem in cur:
                mem['_source_iid'] = iid
            prefix_memories.extend(cur)
    return aggregated


def format_memory(m: dict, memory_id: int) -> dict:
    """Return a new memory dict with keys ordered as: memory_id, title, content, then other keys.
    Leaves values untouched; fills missing title/content with empty string.
    """
    nm = {
        'memory_id': memory_id,
        'title': m.get('title', ''),
        'content': m.get('content', ''),
    }
    if WITH_IID_INFO and '_source_iid' in m:
        nm['source_iid'] = m['_source_iid']
    for k, v in m.items():
        if k not in ('memory_id', 'title', 'content', '_source_iid'):
            nm[k] = v
    return nm


def main():
    grouped = load_grouped()
    result = {}
    for project, items in grouped.items():
        # items: [[iid, ts], ...]
        aggregated = aggregate_for_project(items)
        result[project] = aggregated

    output_path = OUTPUT_PATH
    if WITH_IID_INFO:
        output_path = OUTPUT_PATH.parent / (OUTPUT_PATH.stem + '_with_iid' + OUTPUT_PATH.suffix)
    
    with output_path.open('w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(str(output_path))
    for project, aggregated in result.items():
        print(f"Project: {project} (instances={len(aggregated)})")
        for entry in aggregated:
            iid = entry.get('instance_id', '')
            cnt = len(entry.get('memories', []))
            print(f"  {iid}: {cnt}")
        print("-----")


if __name__ == '__main__':
    main()
