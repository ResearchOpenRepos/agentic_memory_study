#!/usr/bin/env python3
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABEL_DIR = ROOT / 'llm_memory' / 'relevant_memories_human_check'
PRED_PATH = ROOT / 'scripts' / 'predecessor_memories_by_project.json'
OUTPUT_PATH = ROOT / 'scripts' / 'related_memories_extracted.json'
DST_DIR = ROOT / 'memory' / 'memory_bugfix_related_0109'


def load_pred_index():
    data = json.load(PRED_PATH.open('r', encoding='utf-8'))
    index = {}
    for items in data.values():
        for entry in items:
            iid = entry.get('instance_id')
            mems = entry.get('memories') or []
            if isinstance(iid, str) and isinstance(mems, list):
                index[iid] = mems
    return index


def extract_case(fp: Path, index: dict):
    try:
        data = json.load(fp.open('r', encoding='utf-8'))
    except Exception:
        return []
    labels = data.get('labels') or []
    related_ids = set()
    for it in labels:
        if not isinstance(it, dict):
            continue
        if it.get('is_related') is True:
            mid = it.get('memory_id')
            if isinstance(mid, int):
                related_ids.add(mid)
    case = fp.name[:-len('_related.json')]
    mems = index.get(case) or []
    out = []
    for m in mems:
        if not isinstance(m, dict):
            continue
        if m.get('memory_id') in related_ids:
            out.append(m)
    return out


def main():
    index = load_pred_index()
    result = {}
    files = sorted(LABEL_DIR.glob('*_related.json'))
    for fp in files:
        case = fp.name[:-len('_related.json')]
        result[case] = extract_case(fp, index)
    with OUTPUT_PATH.open('w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(str(OUTPUT_PATH))
    print('cases:', len(files))
    non_empty = sum(1 for v in result.values() if isinstance(v, list) and len(v) > 0)
    print('non_empty_cases:', non_empty)
    DST_DIR.mkdir(parents=True, exist_ok=True)
    created = 0
    for case, mems in result.items():
        if not isinstance(mems, list) or len(mems) == 0:
            continue
        pure = []
        for m in mems:
            if isinstance(m, dict):
                pm = {k: v for k, v in m.items() if k != 'memory_id'}
                pure.append(pm)
        if pure:
            out_path = DST_DIR / f"{case}_1_memories.json"
            with out_path.open('w', encoding='utf-8') as f:
                json.dump(pure, f, ensure_ascii=False, indent=2)
            created += 1
    print('dir_output:', str(DST_DIR))
    print('dir_files_created:', created)


if __name__ == '__main__':
    main()
