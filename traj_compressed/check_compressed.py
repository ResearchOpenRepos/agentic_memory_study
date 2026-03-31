#!/usr/bin/env python3
import json
import sys
import shutil
from pathlib import Path
from typing import List

BASE = Path(__file__).resolve().parent.parent
OUT_DIR = BASE / 'traj_compressed' / 'compressed_trajs'
PURE_DIR = BASE / 'memory' / 'processed_trajs_pure'
RETRY_DIR = BASE / 'memory' / 'processed_trajs_pure_retry'


def check_file(fp: Path):
    try:
        data = json.loads(fp.read_text(encoding='utf-8'))
    except Exception as e:
        return False, f'JSON load error: {e}'

    if not isinstance(data, dict):
        return False, 'Top-level JSON is not an object'

    total_steps = data.get('total_steps')
    processed_steps = data.get('processed_steps')
    steps = data.get('steps')

    if not isinstance(total_steps, int) or not isinstance(processed_steps, int):
        return False, f'invalid total_steps/processed_steps types: {type(total_steps).__name__}/{type(processed_steps).__name__}'

    if total_steps <= 0 or total_steps != processed_steps:
        return False, f'total_steps={total_steps} processed_steps={processed_steps} (must be equal and > 0)'

    if not isinstance(steps, list):
        return False, 'steps is not a list'

    if len(steps) != total_steps:
        return False, f'steps length {len(steps)} != total_steps {total_steps}'

    seq = []
    for i, row in enumerate(steps):
        if not isinstance(row, dict):
            return False, f'steps[{i}] is not an object'
        sn = row.get('step_number')
        if sn is None:
            return False, f'steps[{i}].step_number missing'
        try:
            sn_int = int(str(sn).strip())
        except Exception:
            return False, f'steps[{i}].step_number invalid: {sn}'
        seq.append(sn_int)

    expected = list(range(1, total_steps + 1))
    if seq != expected:
        return False, f'step_number sequence {seq[:10]}... != {expected[:10]}...'

    return True, 'OK'


def _find_input_files(iid: str) -> List[Path]:
    candidates: List[Path] = []
    # Try exact (no attempt)
    p1 = PURE_DIR / f'{iid}_processed.json'
    if p1.exists():
        candidates.append(p1)
    # Try attempts (e.g., _1, _2)
    for p in PURE_DIR.glob(f'{iid}_*_processed.json'):
        candidates.append(p)
    return candidates


def main():
    if not OUT_DIR.exists():
        print(f'[ERROR] Output directory not found: {OUT_DIR}')
        sys.exit(1)

    files = sorted(OUT_DIR.glob('*.json'))
    if not files:
        print(f'[WARN] No JSON files found in: {OUT_DIR}')
        sys.exit(0)

    total = 0
    ok = 0
    fail = 0
    for fp in files:
        total += 1
        passed, msg = check_file(fp)
        if passed:
            ok += 1
        else:
            fail += 1
            print(f'[FAIL] {fp}: {msg}')
            # Attempt to copy corresponding input file(s) for retry
            try:
                data = json.loads(fp.read_text(encoding='utf-8'))
                iid = data.get('instance_id')
                if not isinstance(iid, str) or not iid:
                    # Fallback: derive iid from filename prefix
                    name = fp.name
                    if name.endswith('_compressed.json'):
                        iid = name[:-len('_compressed.json')]
                    else:
                        iid = name.replace('.json', '')
                RETRY_DIR.mkdir(parents=True, exist_ok=True)
                inputs = _find_input_files(iid)
                if not inputs:
                    print(f'[COPY-NO-SOURCE] iid={iid} → no matching input in {PURE_DIR}')
                else:
                    for src in inputs:
                        dst = RETRY_DIR / src.name
                        try:
                            shutil.copy2(src, dst)
                            print(f'[COPY] {src} → {dst}')
                        except Exception as ce:
                            print(f'[COPY-FAIL] {src} → {dst}: {ce}')
            except Exception as ie:
                print(f'[COPY-ERROR] Unable to stage retry inputs for {fp}: {ie}')

    print('=' * 80)
    print(f'Total files: {total} | OK: {ok} | FAIL: {fail}')
    sys.exit(0 if fail == 0 else 1)


if __name__ == '__main__':
    main()
