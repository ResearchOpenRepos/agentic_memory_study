#!/usr/bin/env python3
"""
Check the consistency of memory_id sequences in classification results.
Similar to check_related_labels.py but for memory classification files.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TAGS_DIR = ROOT / "llm_memory" / "memory_tags"


def load_json(path: Path) -> Dict[str, Any]:
    """Load JSON file safely."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def validate_sequence(labels: List[Dict[str, Any]], total_mems: int) -> Tuple[bool, str]:
    """
    Validate that memory_id sequence is strictly increasing from 1 to total_mems.
    
    Returns:
        (is_valid, message)
    """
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


def list_classification_files(dir_path: Path) -> List[Path]:
    """List all classification JSON files in directory."""
    return sorted([p for p in dir_path.glob("*_classifications.json") if p.is_file()])


def check_file(path: Path) -> Tuple[bool, str, str]:
    """
    Check a single classification file.
    
    Returns:
        (is_valid, message, project_name)
    """
    obj = load_json(path)
    project = str(obj.get("project", path.stem))
    total_mems = obj.get("total_memories")
    labels = obj.get("labels", [])
    
    ok, msg = validate_sequence(labels, int(total_mems) if total_mems is not None else -1)
    prefix = "✓ PASS" if ok else "✗ FAIL"
    return ok, f"{prefix} | project={project} | total_mems={total_mems} | labels_len={len(labels)} | {msg}", project


def check_all_projects_file(path: Path) -> Tuple[int, int, List[str]]:
    """
    Check the all_projects_classifications.json file.
    
    Returns:
        (ok_count, error_count, error_messages)
    """
    obj = load_json(path)
    if not isinstance(obj, dict):
        return 0, 1, ["all_projects_classifications.json is not a valid JSON object"]
    
    ok_count = 0
    error_count = 0
    error_messages = []
    
    for project, proj_data in sorted(obj.items()):
        total_mems = proj_data.get("total_memories")
        labels = proj_data.get("labels", [])
        ok, msg = validate_sequence(labels, int(total_mems) if total_mems is not None else -1)
        
        if ok:
            ok_count += 1
        else:
            error_count += 1
            error_messages.append(f"{project} | {msg}")
    
    return ok_count, error_count, error_messages


def main():
    ap = argparse.ArgumentParser(description="Check memory_id sequence consistency in classification results")
    ap.add_argument("--dir", default=str(TAGS_DIR), help="Directory containing classification files")
    ap.add_argument("--limit", type=int, default=0, help="Max files to check (0 = all)")
    ap.add_argument("--check_all", action="store_true", help="Check all_projects_classifications.json")
    args = ap.parse_args()

    target_dir = Path(args.dir).resolve()
    if not target_dir.exists():
        print(f"[Error] Directory does not exist: {target_dir}")
        sys.exit(2)

    if args.check_all:
        all_file = target_dir / "all_projects_classifications.json"
        if not all_file.exists():
            print(f"[Error] File does not exist: {all_file}")
            sys.exit(2)
        
        print(f"[Checking] {all_file}")
        ok_count, err_count, error_messages = check_all_projects_file(all_file)
        total = ok_count + err_count
        ok_pct = (ok_count / total * 100.0) if total > 0 else 0.0
        err_pct = (err_count / total * 100.0) if total > 0 else 0.0
        
        print(f"\n[Summary] total_projects={total} | pass={ok_count} ({ok_pct:.1f}%) | fail={err_count} ({err_pct:.1f}%)")
        
        if err_count > 0:
            print("\n[Failed Projects]:")
            for msg in error_messages:
                print(f"  {msg}")
            sys.exit(1)
        else:
            print("\n✓ All projects have valid memory_id sequences!")
        return

    files = list_classification_files(target_dir)
    if args.limit and args.limit > 0:
        files = files[:args.limit]
    
    total = len(files)
    if total == 0:
        print(f"[Info] No classification files found in {target_dir}")
        return
    
    ok_count = 0
    err_count = 0
    error_lines: List[str] = []
    failed_projects: List[str] = []
    
    print(f"[Checking] {total} classification files in {target_dir}\n")
    
    for fp in files:
        ok, line, project = check_file(fp)
        print(line)
        if ok:
            ok_count += 1
        else:
            err_count += 1
            error_lines.append(f"{fp.name} | {line}")
            failed_projects.append(project)
    
    ok_pct = (ok_count / total * 100.0) if total > 0 else 0.0
    err_pct = (err_count / total * 100.0) if total > 0 else 0.0
    
    print("\n" + "=" * 80)
    print(f"[Summary] total={total} | pass={ok_count} ({ok_pct:.1f}%) | fail={err_count} ({err_pct:.1f}%)")
    
    if err_count > 0:
        print("\n[Failed Files]:")
        for ln in error_lines:
            print(f"  {ln}")
        
        retry_file = target_dir / "retry_projects.txt"
        retry_projects = sorted(set(failed_projects))
        retry_file.write_text("\n".join(retry_projects), encoding="utf-8")
        print(f"\n[Output] Retry projects written to: {retry_file} | count={len(retry_projects)}")
        sys.exit(1)
    else:
        print("\n✓ All files have valid memory_id sequences!")


if __name__ == "__main__":
    main()
