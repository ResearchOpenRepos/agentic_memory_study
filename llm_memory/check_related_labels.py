#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RELATED_DIR = ROOT / "llm_memory" / "relevant_memories_human_check"
RETRY_FILE = ROOT / "llm_memory" / "retry_instance_ids.txt"


def load_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def validate(labels: List[Dict[str, Any]], total_mems: int) -> Tuple[bool, str]:
    if not isinstance(labels, list):
        return False, "labels is not a list"
    if not isinstance(total_mems, int):
        return False, "total_mems is not an integer"
    if total_mems == 0:
        if len(labels) == 0:
            return True, "total_mems is 0, labels is empty"
        return False, f"total_mems is 0 but labels has length {len(labels)}"
    if total_mems < 0:
        return False, "total_mems is negative"
    if len(labels) != total_mems:
        return False, f"labels length {len(labels)} != total_mems {total_mems}"
    for idx, row in enumerate(labels, start=1):
        try:
            mid = int(row.get("memory_id"))
        except Exception:
            return False, f"Element at position {idx} missing or invalid memory_id"
        if mid != idx:
            return False, f"memory_id at position {idx} is {mid}, expected {idx}"
    return True, f"Sequence strictly increasing from 1 to {total_mems}"


def list_cases(dir_path: Path) -> List[Path]:
    return sorted([p for p in dir_path.glob("*.json") if p.is_file()])


def check_file(path: Path) -> Tuple[bool, str, str]:
    obj = load_json(path)
    instance_id = str(obj.get("instance_id", path.stem))
    total_mems = obj.get("total_mems")
    labels = obj.get("labels", [])
    ok, msg = validate(labels, int(total_mems) if total_mems is not None else -1)
    prefix = "✓ PASS" if ok else "✗ FAIL"
    return ok, f"{prefix} | instance_id={instance_id} | total_mems={total_mems} | labels_len={len(labels)} | {msg}", instance_id


def main():
    ap = argparse.ArgumentParser(description="Check memory_id sequence consistency in relevant_memories_human_check")
    ap.add_argument("--dir", default=str(RELATED_DIR), help="Directory containing related label results")
    ap.add_argument("--limit", type=int, default=0, help="Max files to check (0 = all)")
    args = ap.parse_args()

    target_dir = Path(args.dir).resolve()
    if not target_dir.exists():
        print(f"[Error] Directory does not exist: {target_dir}")
        sys.exit(2)

    files = list_cases(target_dir)
    if args.limit and args.limit > 0:
        files = files[: args.limit]
    total = len(files)
    ok_count = 0
    err_count = 0
    error_lines: List[str] = []
    failed_ids: List[str] = []
    for fp in files:
        ok, line, iid = check_file(fp)
        if ok:
            ok_count += 1
        else:
            err_count += 1
            error_lines.append(f"{fp.name} | {line}")
            failed_ids.append(iid)
    ok_pct = (ok_count / total * 100.0) if total > 0 else 0.0
    err_pct = (err_count / total * 100.0) if total > 0 else 0.0
    print(f"[Summary] total={total} | pass={ok_count} ({ok_pct:.1f}%) | fail={err_count} ({err_pct:.1f}%)")
    if err_count > 0:
        print("[Failed Files]:")
        for ln in error_lines:
            print(f"  {ln}")
    retry_ids = sorted(set(failed_ids))
    RETRY_FILE.write_text("\n".join(retry_ids), encoding="utf-8")
    print(f"[Output] Retry instances written to: {RETRY_FILE} | count={len(retry_ids)}")
    if err_count > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
