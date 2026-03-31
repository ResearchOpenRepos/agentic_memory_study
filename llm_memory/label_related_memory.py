#!/usr/bin/env python3
import argparse
import json
import sys
import time
import random
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is on sys.path for sibling package imports
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.llm_client import LLMClient

COMPRESSED_DIR = ROOT / 'traj_compressed' / 'compressed_trajs'
PREDS_JSON = ROOT / 'scripts' / 'predecessor_memories_by_project.json'
OUT_DIR = ROOT / 'llm_memory' / 'relevant_memories_annotation_via_llm' / 'gpt5'
CONFIG_PATH = ROOT / 'llm_memory' / 'config.json'
SYSTEM_PROMPT_BASE = (
    """
<task>
You are a memory relevance analyzer for coding agent systems. Determine which memories are ACTUALLY RELEVANT to a task based on its compressed execution trajectory.

A memory is "related" if the agent would benefit from consulting it during execution - meaning it contains knowledge that directly solves problems, provides critical context, or offers applied implementation patterns.

Be PRECISE and CONSERVATIVE - only mark as related when there is clear, concrete evidence.
</task>

You will later receive these inputs from the user:
- Task information (Instance ID)
- Compressed execution trajectory summary (task description + agent action steps)
- Candidate memories for the current batch
Evaluate relevance strictly based on those inputs.

<relevance_criteria>
A memory is RELATED (True) if it meets ANY of these criteria with CONCRETE EVIDENCE:

**1. Direct Problem-Solution Match**
- Trajectory encounters an error/bug/challenge that the memory addresses
- Memory provides the solution or fix that was applied
- Evidence: Specific error messages, exceptions, or symptoms in both trajectory and memory

**2. Implementation Knowledge Applied**
- Trajectory implements functionality requiring the specific knowledge in the memory
- Memory explains APIs, patterns, or decisions that guided implementation
- Evidence: Trajectory modifies files/functions mentioned in memory; memory describes implementation details that were used

**3. Critical Codebase Context**
- Memory provides essential understanding of the module/component being modified
- Without this context, agent would make mistakes or need trial-and-error
- Evidence: Memory explains non-obvious behaviors/constraints; trajectory's actions show awareness of these concepts

**4. Preventive/Verification Knowledge**
- Memory describes pitfalls or edge cases that trajectory explicitly handles
- Memory explains testing strategies that were followed
- Evidence: Trajectory includes checks/tests for scenarios memory warns about

---

A memory is NOT RELATED (False) if:

**Exclusion 1**: Different problem domain (completely different feature/module/technology)
**Exclusion 2**: Surface keyword overlap only (shares terms but addresses different concerns)
**Exclusion 3**: Generic advice (general programming wisdom applicable everywhere)
**Exclusion 4**: Obsolete code paths (references files/functions trajectory never touches)
**Exclusion 5**: Marginal connection (loosely related but wouldn't actually help execution)

</relevance_criteria>

<evaluation_steps>
For each memory:

1. **Identify Overlap**: What files, functions, errors, or concepts appear in BOTH trajectory and memory?

2. **Assess Relevance**: Does the memory provide knowledge the agent needed/used? Would consulting it have helped?

3. **Apply Criteria**: Does it meet ANY of criteria 1-4 with evidence? Does it hit ANY exclusion rules?

4. **Decide**: 
   - True ONLY if criteria satisfied AND no exclusions
   - False if no clear relevance or any exclusion applies
   - When uncertain → False (be conservative)

</evaluation_steps>

<output_format>
Return a JSON array with this exact structure:

[
  {
    "memory_id": 1,
    "title": "System tags enforced via config",
    "is_related": true,
    "reason": "Direct implementation knowledge. Trajectory modifies src/topics/tags.js to enforce systemTags validation (traj lines 45-67), matching memory's description of meta.config.systemTags mechanism. Agent applied this exact knowledge."
  },
  {
    "memory_id": 2,
    "title": "Database connection pooling",
    "is_related": false,
    "reason": ""
  }
]

**Requirements**:
- Valid JSON only (no markdown, no extra text)
- One entry per memory in input order
- Boolean: lowercase `true` or `false`
- Reason: 2-4 sentences with specific evidence (file names, line numbers, function names, errors) when True; empty string "" when False
- Conservative: if uncertain, choose False

</output_format>
    """
)


def load_prompt() -> str:
    return SYSTEM_PROMPT_BASE


def _resolve_compressed_file(iid: str) -> Path:
    """Find matching compressed trajectory file: supports <iid>_compressed.json or <iid>*_compressed.json.
    If iid ends with _1/_2, try removing suffix and matching.
    """
    direct = COMPRESSED_DIR / f'{iid}_compressed.json'
    if direct.exists():
        return direct
    candidates = sorted(COMPRESSED_DIR.glob(f'{iid}*_compressed.json'))
    if candidates:
        return candidates[0]
    if iid.endswith('_1') or iid.endswith('_2'):
        base = iid.rsplit('_', 1)[0]
        candidates2 = sorted(COMPRESSED_DIR.glob(f'{base}*_compressed.json'))
        if candidates2:
            return candidates2[0]
    raise FileNotFoundError(f'Compressed file not found for iid={iid} in {COMPRESSED_DIR}')


def extract_original_description(context_header: str) -> str:
    """Extract content after "===== Below is the original description of this task: =====" marker.
    If marker not found, return original string.
    """
    marker = '===== Below is the original description of this task: ====='
    idx = context_header.find(marker)
    if idx == -1:
        return context_header.strip()
    return context_header[idx + len(marker):].strip()


def steps_to_selected_json(steps: List[Dict[str, Any]]) -> str:
    """Keep only step_number and intent_and_result fields, output as JSON string."""
    selected: List[Dict[str, Any]] = []
    for s in steps:
        selected.append({
            'step_number': str(s.get('step_number', '')),
            'intent_and_result': str(s.get('intent_and_result', '')),
        })
    return json.dumps(selected, ensure_ascii=False, indent=2)


def load_preds() -> Dict[str, List[Dict[str, Any]]]:
    data = json.loads(PREDS_JSON.read_text(encoding='utf-8'))
    index: Dict[str, List[Dict[str, Any]]] = {}
    for _proj, entries in data.items():
        for e in entries:
            iid = e.get('instance_id')
            mems = e.get('memories', [])
            if iid:
                index[iid] = mems
    return index


def list_all_cases() -> List[Path]:
    return sorted(COMPRESSED_DIR.glob('*.json'))


def parse_iid_from_compressed(path: Path) -> str:
    name = path.name
    suf = '_compressed.json'
    return name[:-len(suf)] if name.endswith(suf) else name.replace('.json', '')




def try_parse_json_array(text: str) -> List[Dict[str, Any]]:
    try:
        data = json.loads(text)
        return data if isinstance(data, list) else []
    except Exception:
        pass
    start = text.find('[')
    end = text.rfind(']')
    if start != -1 and end != -1 and end > start:
        snippet = text[start:end + 1]
        try:
            data = json.loads(snippet)
            return data if isinstance(data, list) else []
        except Exception:
            return []
    return []

def print_progress(instance_id: str, processed: int, total: int, width: int = 30) -> None:
    """Progress bar style consistent with traj_compressed/compress_trajs.py.
    Updates on same line with \r, e.g.: [██████░░░░░░░░░░░░░░] 20.0% (1/5) | iid
    """
    total = total or 1
    ratio = processed / total
    if ratio < 0:
        ratio = 0.0
    if ratio > 1:
        ratio = 1.0
    filled = int(width * ratio)
    bar = '█' * filled + '░' * (width - filled)
    sys.stdout.write(f'\r[{bar}] {ratio*100:5.1f}% ({processed}/{total}) | {instance_id}')
    sys.stdout.flush()


def label_case(iid: str, mems_per_batch: int = 30) -> Path:
    cpath = _resolve_compressed_file(iid)
    real_iid = parse_iid_from_compressed(cpath)
    comp_obj = json.loads(cpath.read_text(encoding='utf-8'))
    if not isinstance(comp_obj, dict):
        raise ValueError(f'Compressed file is not a JSON object: {cpath}')
    context_header = str(comp_obj.get('context_header', ''))
    original_desc = extract_original_description(context_header)
    steps = comp_obj.get('steps', [])
    steps_json_str = steps_to_selected_json(steps if isinstance(steps, list) else [])

    preds = load_preds()
    if real_iid not in preds:
        raise RuntimeError(f'Predecessor memories not found for instance_id: {real_iid}')
    all_mems = preds[real_iid]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f'{real_iid}_related.json'

    prompt_base = load_prompt()
    total_batches = (len(all_mems) + mems_per_batch - 1) // mems_per_batch if mems_per_batch > 0 else 0
    print('=' * 80, flush=True)
    print(
        f"[Case] instance_id={real_iid} | total_mems={len(all_mems)} | mems_per_batch={mems_per_batch} | total_batches={total_batches}",
        flush=True,
    )
    # Initialize progress to 0/total_batches (same-line refresh)
    print_progress(real_iid, 0, total_batches)

    client = LLMClient()
    labels: Dict[int, Dict[str, Any]] = {}

    total = len(all_mems)
    start = 0
    batch_idx = 0
    t_start = time.time()
    while start < total:
        batch_idx += 1
        end = min(start + mems_per_batch, total)
        window = all_mems[start:end]
        print(
            f"[Batch {batch_idx}/{total_batches}] range={start}-{end - 1} | count={end - start}",
            flush=True,
        )
        mem_block = json.dumps(window, ensure_ascii=False, indent=2)

        sys_prompt = prompt_base
        user_prompt = (
            f"## Task Information\nInstance ID: {real_iid}\n\n"
            f"## Compressed Execution Trajectory (Summary)\n"
            f"Task Description:\n{original_desc}\n\n"
            "Agent Action Steps\n" + steps_json_str + "\n\n" +
            f"## Candidate Memories (Batch {batch_idx}/{total_batches})\n{mem_block}\n\n"
            "Return ONLY a JSON array. Each object must include: memory_id, is_related, and reason."
        )

        messages = [
            {'role': 'system', 'content': sys_prompt},
            {'role': 'user', 'content': user_prompt},
        ]

        t0 = time.time()
        resp = client.create_chat_completion(messages)
        dt_llm = time.time() - t0
        print(f"[LLM] completion elapsed={dt_llm:.1f}s", flush=True)
        try:
            content = resp['choices'][0]['message']['content']
        except Exception:
            content = json.dumps(resp, ensure_ascii=False)
        rows = try_parse_json_array(content)
        for r in rows:
            try:
                mid = int(r.get('memory_id'))
                rel_raw = r.get('is_related')
                rel_bool = rel_raw if isinstance(rel_raw, bool) else str(rel_raw).strip().lower() == 'true'
                labels[mid] = {
                    'memory_id': mid,
                    'is_related': bool(rel_bool),
                    'reason': str(r.get('reason', '')),
                }
            except Exception:
                continue
        print(f"[Parse] rows={len(rows)} | labels_cumulative={len(labels)}", flush=True)
        # Update progress bar on same line, consistent with compress_trajs.print_progress style
        print_progress(real_iid, batch_idx, total_batches)
        start = end

    labeled_list = sorted(labels.values(), key=lambda x: x['memory_id'])
    # Finalize progress bar and add newline to avoid overwriting subsequent Summary output
    print_progress(real_iid, total_batches, total_batches)
    sys.stdout.write('\n')
    sys.stdout.flush()
    summary = {
        'instance_id': real_iid,
        'total_mems': len(all_mems),
        'mems_per_batch': mems_per_batch,
        'labeled_count': len(labeled_list),
        'labels': labeled_list,
    }
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('=' * 80, flush=True)
    print(
        f"[Summary] instance_id={real_iid} | total_mems={len(all_mems)} | labeled_count={len(labeled_list)} | output={out_path}",
        flush=True,
    )
    return out_path


def main():
    ap = argparse.ArgumentParser(description='Label related memories for a single case using compressed_trajs')
    ap.add_argument('--config', required=False, default=str(CONFIG_PATH), help='Path to JSON config file')
    ap.add_argument('--instance_id', required=False, help='Target instance ID')
    ap.add_argument('--mems_per_batch', type=int, required=False, help='Memory candidates per batch')
    # Parallel sharding options (consistent style and naming with compress_trajs.py)
    ap.add_argument('--process_all', action='store_true', help='Process all cases in compressed_trajs with parallel shards')
    ap.add_argument('--seed', type=int, default=42, help='Deterministic shuffle seed when processing all')
    ap.add_argument('--shards', type=int, default=5, help='Number of parallel shards when processing all')
    ap.add_argument('--logs_dir', required=False, default=str(ROOT / 'llm_memory' / 'parallel_logs'), help='Directory to store per-shard logs')
    ap.add_argument('--case_file', required=False, help='Run sequentially over listed cases (one filename per line, relative to traj_compressed/compressed_trajs)')
    ap.add_argument('--skip_existing', action='store_true', help='Skip cases whose related output already exists (resume)')
    ap.add_argument('--process_retry', action='store_true', help='Process retry cases from retry_instance_ids.txt with parallel shards')
    ap.add_argument('--retry_file', required=False, default=str(ROOT / 'llm_memory' / 'retry_instance_ids.txt'), help='Path to retry instance_id list file')
    args = ap.parse_args()

    # Load config and merge with CLI args
    def load_config(p: Path) -> Dict[str, Any]:
        try:
            return json.loads(p.read_text(encoding='utf-8'))
        except Exception:
            return {}

    cfg = load_config(Path(args.config))
    mems_per_batch = int(args.mems_per_batch if args.mems_per_batch is not None else cfg.get('mems_per_batch', 30))
    instance_id = args.instance_id if args.instance_id is not None else cfg.get('instance_id')

    if args.case_file:
        case_file = Path(args.case_file)
        if not case_file.exists():
            print(f'[Error] case_file not found: {case_file}')
            sys.exit(2)
        lines = [ln.strip() for ln in case_file.read_text(encoding='utf-8').splitlines() if ln.strip()]
        total = len(lines)
        successes = 0
        failures = 0
        print(f'[Batch] Total cases to process: {total} | case_file={case_file}')
        for idx, name in enumerate(lines, start=1):
            try:
                # name is the compressed filename, e.g., xxx_compressed.json
                iid = parse_iid_from_compressed(Path(name))
            except Exception as e:
                print(f"[Skip][{idx}/{total}] Bad filename '{name}': {e}")
                failures += 1
                continue
            print('=' * 80)
            print(f'[Case {idx}/{total}] Start → {iid} | mems_per_batch={mems_per_batch}')
            t0 = time.time()
            try:
                # Skip cases whose output already exists (simple resume semantics)
                out_path = OUT_DIR / f'{iid}_related.json'
                if args.skip_existing and out_path.exists():
                    dt = time.time() - t0
                    print(f'[Done][{idx}/{total}] {iid} → {out_path} | elapsed: {dt:.1f}s (skip_existing)')
                    successes += 1
                    continue
                out_path = label_case(iid, mems_per_batch=mems_per_batch)
                dt = time.time() - t0
                print(f'[Done][{idx}/{total}] {iid} → {out_path} | elapsed: {dt:.1f}s')
                successes += 1
            except SystemExit as se:
                dt = time.time() - t0
                print(f'[Fail][{idx}/{total}] {iid} | system-exit: code={se.code} | elapsed: {dt:.1f}s')
                failures += 1
            except Exception as e:
                dt = time.time() - t0
                print(f'[Fail][{idx}/{total}] {iid} | error: {e} | elapsed: {dt:.1f}s')
                failures += 1
        print('=' * 80)
        print(f'[Summary] total={total} | success={successes} | fail={failures}')
        return

    if args.process_retry:
        retry_path = Path(args.retry_file)
        if not retry_path.exists():
            print(f'[Error] retry_file not found: {retry_path}')
            sys.exit(2)
        iids = [ln.strip() for ln in retry_path.read_text(encoding='utf-8').splitlines() if ln.strip()]
        files: List[Path] = []
        bad: List[str] = []
        for iid in iids:
            try:
                files.append(_resolve_compressed_file(iid))
            except Exception:
                bad.append(iid)
        print(f'[Retry] total_iids={len(iids)} | resolved={len(files)} | unresolved={len(bad)}')
        if bad:
            print('\n'.join(f'[Retry][Unresolved] {x}' for x in bad))
        if not files:
            print('[Error] no retry cases resolved')
            sys.exit(2)
        rng = random.Random(args.seed)
        shuffled = files[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        base = n // args.shards
        rem = n % args.shards
        parts: List[List[Path]] = []
        start_idx = 0
        for i in range(args.shards):
            size = base + (1 if i < rem else 0)
            parts.append(shuffled[start_idx:start_idx + size])
            start_idx += size
        shard_root = ROOT / 'llm_memory' / 'shards' / f'seed_{args.seed}'
        shard_root.mkdir(parents=True, exist_ok=True)
        for old in shard_root.glob('shard_*.txt'):
            try:
                old.unlink()
            except Exception:
                pass
        shard_files: List[Path] = []
        for i, lst in enumerate(parts, start=1):
            fp = shard_root / f'shard_{i}.txt'
            with fp.open('w', encoding='utf-8') as f:
                for p in lst:
                    f.write(p.name + '\n')
            shard_files.append(fp)
        logs_dir = Path(args.logs_dir)
        logs_dir.mkdir(parents=True, exist_ok=True)
        procs: List[subprocess.Popen] = []
        log_fds = []
        start_ts = time.time()
        for i, sf in enumerate(shard_files, start=1):
            log_path = logs_dir / f'shard_{i}.log'
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                '--case_file', str(sf),
                '--mems_per_batch', str(mems_per_batch),
            ]
            if args.skip_existing:
                cmd.append('--skip_existing')
            print(f'[Spawn][Retry] shard {i}: {cmd} → log={log_path}')
            f_out = log_path.open('w')
            p = subprocess.Popen(cmd, stdout=f_out, stderr=subprocess.STDOUT)
            procs.append(p)
            log_fds.append(f_out)
        exit_codes: List[int] = []
        for i, p in enumerate(procs, start=1):
            code = p.wait()
            exit_codes.append(code)
            print(f'[Retry][Shard {i}] exited with code {code}')
        for f in log_fds:
            try:
                f.close()
            except Exception:
                pass
        dt = time.time() - start_ts
        ok = sum(1 for c in exit_codes if c == 0)
        fail = len(exit_codes) - ok
        print('=' * 80)
        print(f'[Retry Summary] shards={args.shards} | ok={ok} | fail={fail} | elapsed={dt:.1f}s')
        return

    # Parallel mode: shard all compressed files, launch subprocesses per shard with independent logs
    if args.process_all:
        files = list_all_cases()
        # Sharding logic: consistent with compress_trajs.py's _partition_cases (even distribution + random shuffle)
        rng = random.Random(args.seed)
        shuffled = files[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        base = n // args.shards
        rem = n % args.shards
        parts: List[List[Path]] = []
        start_idx = 0
        for i in range(args.shards):
            size = base + (1 if i < rem else 0)
            parts.append(shuffled[start_idx:start_idx + size])
            start_idx += size
        shard_root = ROOT / 'llm_memory' / 'shards' / f'seed_{args.seed}'
        shard_root.mkdir(parents=True, exist_ok=True)
        shard_files: List[Path] = []
        for i, lst in enumerate(parts, start=1):
            fp = shard_root / f'shard_{i}.txt'
            with fp.open('w', encoding='utf-8') as f:
                for p in lst:
                    f.write(p.name + '\n')
            shard_files.append(fp)

        logs_dir = Path(args.logs_dir)
        logs_dir.mkdir(parents=True, exist_ok=True)
        procs: List[subprocess.Popen] = []
        log_fds = []
        start_ts = time.time()
        for i, sf in enumerate(shard_files, start=1):
            log_path = logs_dir / f'shard_{i}.log'
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                '--case_file', str(sf),
                '--mems_per_batch', str(mems_per_batch),
            ]
            if args.skip_existing:
                cmd.append('--skip_existing')
            print(f'[Spawn] shard {i}: {cmd} → log={log_path}')
            f_out = log_path.open('w')
            p = subprocess.Popen(cmd, stdout=f_out, stderr=subprocess.STDOUT)
            procs.append(p)
            log_fds.append(f_out)

        exit_codes: List[int] = []
        for i, p in enumerate(procs, start=1):
            code = p.wait()
            exit_codes.append(code)
            print(f'[Shard {i}] exited with code {code}')
        for f in log_fds:
            try:
                f.close()
            except Exception:
                pass

        dt = time.time() - start_ts
        ok = sum(1 for c in exit_codes if c == 0)
        fail = len(exit_codes) - ok
        print('=' * 80)
        print(f'[Parallel Summary] shards={args.shards} | ok={ok} | fail={fail} | elapsed={dt:.1f}s')
        return

    if not instance_id:
        print('[Error] instance_id is required (via --instance_id or config)')
        sys.exit(2)
    out = label_case(instance_id, mems_per_batch=mems_per_batch)
    print(str(out))


if __name__ == '__main__':
    main()
