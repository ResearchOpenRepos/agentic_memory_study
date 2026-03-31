#!/usr/bin/env python3
import argparse
import json
import re
import random
import subprocess
import time
import sys
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from llm.llm_client import LLMClient

PURE_DIR = ROOT / 'memory' / 'processed_trajs_pure'
OUT_DIR = ROOT / 'traj_compressed' / 'compressed_trajs'
CONFIG_PATH = ROOT / 'traj_compressed' / 'config.json'
RAW_SNIPPET_MAX_CHARS = 1200

EXAMPLE_ROWS = [
    {
        'step_number': '1',
        'tool_name': 'str_replace_editor',
        'parameters': 'command: view, path: /repo/router.go, view_range: [145, 180]',
        'intent_and_result': (
            'The agent examines the Router.Find method implementation (lines 145-180 in router.go) '
            'to identify the root cause of index out of range panic. Discovers that pvalues[paramIndex] '
            'is accessed without bounds checking against maxParam, causing crashes when static and param routes coexist.'
        ),
    },
    {
        'step_number': '2',
        'tool_name': 'bash',
        'parameters': 'command: grep -rn "type Context struct" /repo --include="*.go" -A 15',
        'intent_and_result': (
            'The agent searches for Context struct definition to understand pvalues and pnames field allocation. '
            'Locates context.go:23 showing pvalues []string field and confirms it shares maxParam limit with pnames, '
            'revealing the parameter lifecycle management issue.'
        ),
    },
    {
        'step_number': '3',
        'tool_name': 'analyze',
        'parameters': (
            'content: Root cause identified: Router.Find accesses pvalues[paramIndex] without validating paramIndex < len(pvalues). '
            'When Context is reused, stale pvalues from previous requests cause index overflow. '
            'Fix approach: Add bounds check in Router.Find before line 167 where pvalues[paramIndex] = path[...] occurs, '
            'or ensure Context.Reset() properly clears pvalues slice to length 0. The Reset approach is cleaner as it prevents '
            'stale data across request cycles.'
        ),
        'intent_and_result': (
            'The agent analyzes the panic mechanism and evaluates fix strategies. Determines that modifying Context.Reset() '
            'to clear pvalues slice (pvalues = pvalues[:0]) is more robust than adding defensive checks in Router.Find, '
            'as it addresses the root cause of stale context state.'
        ),
    },
    {
        'step_number': '4',
        'tool_name': 'str_replace_editor',
        'parameters': (
            'command: str_replace, path: /repo/context.go, '
            'old_str: original Reset() method without slice cleanup, '
            'new_str: modified Reset() adding pvalues and pnames slice reset to length 0'
        ),
        'intent_and_result': (
            'The agent modifies Context.Reset() method in context.go to properly clear both pvalues and pnames slices '
            'by resetting their length to 0 while preserving underlying capacity. This ensures context reuse across requests '
            'starts with clean parameter state, eliminating the index overflow panic.'
        ),
    },
    {
        'step_number': '5',
        'tool_name': 'bash',
        'parameters': 'command: cd /repo && go test -run TestRouterStaticDynamicConflict -v -count=100',
        'intent_and_result': (
            'The agent runs the specific failing test TestRouterStaticDynamicConflict 100 times to verify '
            'the fix eliminates race conditions and panic under repeated context reuse. All iterations pass, '
            'confirming pvalues reset prevents stale index access across request cycles.'
        ),
    },
    {
        'step_number': '6',
        'tool_name': 'task_done',
        'parameters': '',
        'intent_and_result': (
            'Task completed: Modified Context.Reset() to clear pvalues and pnames slices, fixing panic in Router.Find. '
            'Verified through 100 test iterations that context reuse no longer causes index out of range errors.'
        ),
    },
]

def parse_processed_filename(name: str) -> Tuple[str, Optional[int]]:
    """Parse processed filename and return (iid_base, attempt).
    Supports two formats:
    - <iid_base>_<attempt>_processed.json
    - <iid_base>_processed.json (no attempt)
    """
    if name.endswith('_processed.json'):
        base = name[:-len('_processed.json')]
        if '_' in base:
            segs = base.split('_')
            last = segs[-1]
            if last.isdigit():
                return ('_'.join(segs[:-1]), int(last))
        return (base, None)
    raise ValueError(f'Invalid filename: {name}')


def read_traj(iid: str, attempt: Optional[int] = None) -> List[Dict[str, Any]]:
    """Read processed trajectory for specified iid.
    Rules:
    - If attempt is provided, use <iid>_<attempt>_processed.json; error if not found with available attempts.
    - If attempt is not provided:
        * Prefer <iid>_1_processed.json;
        * If not found, enumerate <iid>_*_processed.json:
            - If only one candidate, use it;
            - If multiple candidates, error with all available attempts (no silent fallback).
        * If no candidates, check <iid>_processed.json (no attempt); use if exists, otherwise error.
    """
    if attempt is not None:
        p = PURE_DIR / f'{iid}_{attempt}_processed.json'
        if not p.exists():
            candidates = sorted(PURE_DIR.glob(f'{iid}_*_processed.json'))
            available = []
            for c in candidates:
                _, att = parse_processed_filename(c.name)
                if att is not None:
                    available.append(att)
            raise FileNotFoundError(
                f'Trajectory file not found: {p}; available attempts: {sorted(set(available))}'
            )
    else:
        p1 = PURE_DIR / f'{iid}_1_processed.json'
        if p1.exists():
            p = p1
        else:
            candidates = sorted(PURE_DIR.glob(f'{iid}_*_processed.json'))
            if len(candidates) == 0:
                p0 = PURE_DIR / f'{iid}_processed.json'
                if p0.exists():
                    p = p0
                else:
                    raise FileNotFoundError(
                        f'No matching trajectory file found: {iid}_1_processed.json or {iid}_*_processed.json or {iid}_processed.json'
                    )
            elif len(candidates) == 1:
                p = candidates[0]
            else:
                attempts = []
                for c in candidates:
                    _, att = parse_processed_filename(c.name)
                    if att is not None:
                        attempts.append(att)
                raise ValueError(
                    f'Instance {iid} has multiple attempts: {sorted(set(attempts))}; please specify attempt in config or parameters'
                )

    data = json.load(p.open('r', encoding='utf-8'))
    if not isinstance(data, list):
        raise ValueError('Trajectory file top-level must be a list')
    return data


def validate_header(traj: List[Dict[str, Any]]) -> Tuple[str, str]:
    if len(traj) < 4:
        raise ValueError('Trajectory too short, must contain at least system, user, assistant, tool')
    if traj[0].get('role') != 'system':
        raise ValueError('First message must be system')
    if traj[1].get('role') != 'user':
        raise ValueError('Second message must be user')
    return str(traj[0].get('content', '')), str(traj[1].get('content', ''))


def build_steps(traj: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group messages by latest logic:
    - Validate first two messages (system, user);
    - After that until end: whenever assistant or user is encountered, start a new step until next assistant or user.
      Tool messages (and any other interleaved messages) are included in that step.
    - No longer enforce validation that tail must be two assistants or last must be task_done.
    """
    steps: List[Dict[str, Any]] = []
    n = len(traj)
    i = 2

    while i < n:
        start_msg = traj[i]
        start_role = start_msg.get('role')
        if start_role not in ('assistant', 'user'):
            i += 1
            continue

        tools: List[Dict[str, Any]] = []
        tcalls = start_msg.get('tool_calls') if start_role == 'assistant' else None
        call_list = tcalls if isinstance(tcalls, list) else []

        j = i + 1
        collected_tool_msgs: List[int] = []
        while j < n and traj[j].get('role') not in ('assistant', 'user'):
            if traj[j].get('role') == 'tool':
                collected_tool_msgs.append(j)
            j += 1

        for idx, t_index in enumerate(collected_tool_msgs):
            fn = None
            if idx < len(call_list):
                entry = call_list[idx]
                fn = entry.get('function') if isinstance(entry, dict) else None
            raw_args = (fn or {}).get('arguments', '') if isinstance(fn, dict) else ''
            args_str = (
                json.dumps(raw_args, ensure_ascii=False) if isinstance(raw_args, (dict, list)) else str(raw_args)
            )
            tools.append({
                'tool_index': t_index,
                'name': str((fn or {}).get('name', '')) if isinstance(fn, dict) else '',
                'arguments': args_str,
                'output': str(traj[t_index].get('content', '')),
            })

        if start_role == 'assistant':
            if len(collected_tool_msgs) == 0 and len(call_list) > 0:
                for idx in range(len(call_list)):
                    entry = call_list[idx]
                    fn = entry.get('function') if isinstance(entry, dict) else None
                    name = str((fn or {}).get('name', '')) if isinstance(fn, dict) else ''
                    raw_args = (fn or {}).get('arguments', '') if isinstance(fn, dict) else ''
                    args_str = (
                        json.dumps(raw_args, ensure_ascii=False) if isinstance(raw_args, (dict, list)) else str(raw_args)
                    )
                    derived_out = str(start_msg.get('content', ''))
                    tools.append({
                        'tool_index': -1,
                        'name': name,
                        'arguments': args_str,
                        'output': derived_out,
                    })

        steps.append({
            'start_index': i,
            'start_role': start_role,
            'start_content': str(start_msg.get('content', '')),
            'tool_calls': tools,
        })

        i = j

    return steps


def render_context(system_content: str, user_content: str) -> str:
    return (
        f'===== Below is the agent\'s system prompt:=====\n```\n{system_content}\n```\n\n'
        f'\n\n===== Below is the original description of this task: =====\n```\n{user_content}\n```'
    )


def print_progress(instance_id: str, processed: int, total: int, width: int = 30) -> None:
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


def render_steps_json(prev_rows: List[Dict[str, str]]) -> str:
    """Render previously analyzed steps as pretty JSON list string for LLM consumption."""
    try:
        return json.dumps(prev_rows, ensure_ascii=False, indent=2)
    except Exception:
        return '[]'


def render_steps_block(start_idx: int, steps: List[Dict[str, Any]], count: int = 5) -> str:
    blocks = []
    for k in range(count):
        idx = start_idx + k
        if idx >= len(steps):
            break
        s = steps[idx]
        title = f'--- Step-{idx + 1} ---'
        role = s.get('start_role', '')
        intent_label = 'Intent' if role == 'assistant' else 'User Note'
        content = [
            f'Start Role: {role}',
            f'{intent_label}: {s.get("start_content", "")}',
        ]
        tools = s.get('tool_calls') or []
        for t in tools:
            name = t.get('name', '')
            args = t.get('arguments', '')
            out = t.get('output', '')
            content.append(f'Tool Name: {name}')
            content.append(f'Parameters: {args}')
            if out:
                content.append(f'Tool Output: {out}')
        blocks.append(title + '\n' + '\n'.join(content))
    return '\n\n'.join(blocks)


def call_llm(prev_rows: List[Dict[str, str]], context_header_text: str, steps_block: str) -> str:
    sys_prompt = (
        'You are a professional Agent trajectory analysis assistant, responsible for summarizing AI Agent execution traces.\n'
        'Your task is to analyze each step and provide a concise summary.\n\n'
        'For each step, provide the following fields:\n'
        '1. step_number: String format, just the number (e.g., "1", "2", "3")\n'
        '2. tool_name: Exact tool name from the trajectory\n'
        '3. parameters: Structured parameter summary\n'
        '4. intent_and_result: Brief explanation combining intent and result\n\n'
        'CRITICAL - Respect data facts:\n'
        '- step_number, tool_name, parameters MUST strictly reflect the actual trajectory data. DO NOT fabricate or modify\n'
        '- If a step has NO tool call (common near task completion), set tool_name to empty string "" and parameters to empty string ""\n'
        '- If a step has tool_name=analyze, set parameters to empty string ""\n'
        '- DO NOT invent tool names or parameters that do not exist in the original trajectory\n\n'
        'Handling parallel tool calls:\n'
        '- If ONE step contains MULTIPLE tool calls executed in parallel, use semicolon ";" to separate them\n'
        '- tool_name field: "tool1; tool2; tool3"\n'
        '- parameters field: "params1; params2; params3" (each follows standard format, separated by semicolons)\n'
        '- Order must match: first tool name corresponds to first parameters, second to second, etc.\n'
        '- Example with 2 parallel calls:\n'
        '  * tool_name: "bash; bash"\n'
        '  * parameters: "command: grep -rn \'Router\' /repo; command: find /repo -name \'*test*.go\'"\n'
        '- Example with 3 parallel calls:\n'
        '  * tool_name: "str_replace_editor; str_replace_editor; bash"\n'
        '  * parameters: "command: view, path: /repo/file1.go; command: view, path: /repo/file2.go; command: go test ./..."\n'
        '- intent_and_result should describe the collective purpose and outcome of all parallel calls\n\n'
        'Parameter formatting rules:\n'
        '- Standard format: "param_a: value_a, param_b: value_b, param_c: value_c, ..."\n'
        '- Include ALL parameters from the original tool call, maintaining order when possible\n'
        '- Use ORIGINAL parameter values, except for these special cases:\n'
        '  * str_replace_editor with command=str_replace/insert: For old_str and new_str, use summarized description instead of full text\n'
        '    Example: "command: str_replace, path: /repo/file.py, old_str: original function definition, new_str: modified function with added validation"\n'
        '  * Similarly, str_replace_editor with command=create: For file_text, use summarized description instead of full text\n'
        '  * For all other parameters and tools: preserve original values (paths, commands, line numbers, etc.)\n'
        '- Examples:\n'
        '  * str_replace_editor view: "command: view, path: /repo/router.go, view_range: [145, 180]"\n'
        '  * bash: "command: grep -rn \'maxParam\' /repo --include=\'*.go\'"\n'
        '  * analyze: "content: Root cause analysis of index overflow in Router.Find method"\n'
        '  * No tool call: "" (empty string)\n\n'
        'Intent_and_result guidelines:\n'
        '- Structure: "The agent [action] [specific target with identifiers] to [purpose]. [Discovery/outcome with technical details]."\n'
        '- Must include concrete identifiers: file names (router.go), function names (Router.Find), variable names (pvalues, maxParam), line numbers\n'
        '- Avoid generic descriptions like "views a file" or "runs a command"\n'
        '- Intent explains WHY with logical reasoning; result describes WHAT was found/achieved\n'
        '- Write as coherent prose (2-3 sentences), not bullet points\n'
        '- For parallel tool calls: synthesize the collective intent and result, mentioning key targets from each call\n\n'
        'Output strictly in JSON array format:\n'
        '[{"step_number":"1","tool_name":"str_replace_editor","parameters":"command: view, path: /file","intent_and_result":"explanation"}]\n\n'
        'Return ONLY a JSON array: no prose, no prefixes/suffixes, and no Markdown code fences.\n\n'
        'Important: If an "Examples (format only)" message is present, treat it purely as guidance for expected granularity and output style;\n'
        'do NOT consider those examples as part of the actual trajectory context. Base your summaries only on the real trajectory content\n'
        'and the "Previously analyzed steps" JSON list when it exists. Do not copy any details from the examples into your summaries.'
    )
    # Build example JSON separately to avoid semantic bias; do not mix with previous context
    example_json = render_steps_json(EXAMPLE_ROWS)
    prev_json = render_steps_json(prev_rows)
    user_prompt = (
        'Please analyze the following Agent execution steps and provide a concise summary for each:\n\n' + steps_block
    )

    messages = [
        {'role': 'system', 'content': sys_prompt},
        {'role': 'user', 'content': context_header_text},
        {'role': 'user', 'content': 'Examples (format and granularity only; NOT context):\n\n' + example_json},
        {'role': 'user', 'content': ('Previously analyzed steps (none yet):\n\n' + prev_json) if not prev_rows else ('Previously analyzed steps (JSON):\n\n' + prev_json)},
        {'role': 'user', 'content': user_prompt},
    ]

    client = LLMClient()
    resp = client.create_chat_completion(messages)
    # Directly return model output text
    try:
        return resp['choices'][0]['message']['content']
    except Exception:
        return json.dumps(resp, ensure_ascii=False)


def try_parse_json_array(text: str) -> List[Dict[str, str]]:
    """Robustly extract JSON array from model output; return empty on failure.
    Supports the following forms:
    - Pure JSON array text
    - JSON in triple-quoted code blocks (```json ... ``` or ``` ... ```)
    - JSON array embedded in natural language (extracted via bracket matching)
    """

    def standardize(data: Any) -> List[Dict[str, str]]:
        rows: List[Dict[str, str]] = []
        if isinstance(data, list):
            for it in data:
                if isinstance(it, dict):
                    rows.append({
                        'step_number': str(it.get('step_number', '')),
                        'tool_name': str(it.get('tool_name', '')),
                        'parameters': str(it.get('parameters', '')),
                        'intent_and_result': str(it.get('intent_and_result', '')),
                    })
        return rows

    # 1) Try parsing entire text directly
    try:
        data = json.loads(text)
        rows = standardize(data)
        if rows:
            return rows
    except Exception:
        pass

    # 2) Try extracting from ```json ... ``` code blocks
    try:
        blocks = re.findall(r"```json\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
        for blk in blocks:
            try:
                data = json.loads(blk)
                rows = standardize(data)
                if rows:
                    return rows
            except Exception:
                continue
    except Exception:
        pass

    # 3) Try extracting from any ``` ... ``` code blocks
    try:
        blocks = re.findall(r"```\s*(.*?)\s*```", text, flags=re.DOTALL)
        for blk in blocks:
            try:
                data = json.loads(blk)
                rows = standardize(data)
                if rows:
                    return rows
            except Exception:
                continue
    except Exception:
        pass

    # 4) Use bracket matching to extract outermost JSON array substring
    def find_matching_array(text_s: str, start_idx: int) -> int:
        depth = 0
        in_str = False
        esc = False
        for j in range(start_idx, len(text_s)):
            ch = text_s[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == '\\':
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == '[':
                    depth += 1
                elif ch == ']':
                    depth -= 1
                    if depth == 0:
                        return j
        return -1

    try:
        i = text.find('[')
        attempts = 0
        while i != -1 and attempts < 50:
            j = find_matching_array(text, i)
            if j != -1:
                candidate = text[i:j + 1]
                try:
                    data = json.loads(candidate)
                    rows = standardize(data)
                    if rows:
                        return rows
                except Exception:
                    pass
            i = text.find('[', i + 1)
            attempts += 1
    except Exception:
        pass

    return []


def compress_traj(iid: str, batch_size: int = 10, attempt: Optional[int] = None, skip_existing: bool = False) -> Path:
    # Early skip if output already exists (resume-friendly)
    # Early skip if output already exists (resume-friendly)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f'{iid}_compressed.json'
    if skip_existing and out_path.exists():
        print(f'[Skip-existing] Output already exists → {out_path}')
        return out_path

    traj = read_traj(iid, attempt=attempt)
    system_content, user_content = validate_header(traj)
    steps = build_steps(traj)

    context_header = render_context(system_content, user_content)
    prev_rows: List[Dict[str, str]] = []

    start = 0
    att_str = f' | attempt: {attempt}' if attempt is not None else ''
    print(f'[Start] Instance: {iid}{att_str} | total steps: {len(steps)} | batch size: {batch_size}')
    while start < len(steps):
        next_end = min(start + batch_size, len(steps))
        batch_idx = (start // batch_size) + 1
        print(f'Batch {batch_idx}: steps {start + 1}..{next_end}')
        block = render_steps_block(start, steps, batch_size)
        parsed: List[Dict[str, str]] = []
        last_content: str = ''
        for retry_idx in range(1, 4):
            content = call_llm(prev_rows, context_header, block)
            last_content = content or ''
            parsed = try_parse_json_array(content)
            if parsed:
                prev_rows.extend(parsed)
                break
            else:
                print(f'[Warn] Attempt {retry_idx}/3: parse failed for steps {start + 1}..{next_end} (model did not return JSON array)')
        if not parsed:
            print(f'\n[ERROR] Unable to parse model output after 3 retries for steps {start + 1}..{next_end}. Aborting.')
            if last_content:
                snippet = last_content[:RAW_SNIPPET_MAX_CHARS]
                print('[DEBUG] Raw model output (truncated):')
                print(snippet)
            else:
                print('[DEBUG] Raw model output is empty.')
            sys.exit(1)
        start += batch_size
        processed = min(start, len(steps))
        print_progress(iid, processed, len(steps))
        sys.stdout.write('\n')

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f'{iid}_compressed.json'
    payload: Dict[str, Any] = {
        'instance_id': iid,
        'context_header': context_header,
        'steps': prev_rows,
        'total_steps': len(steps),
        'processed_steps': min(start, len(steps)),
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    sys.stdout.write('\n')
    print(f'[Done] Saved compressed JSON → {out_path}')
    return out_path


def load_config(path: Path) -> Dict[str, Any]:
    if path.exists():
        try:
            return json.load(path.open('r', encoding='utf-8'))
        except Exception:
            return {}
    return {}


def auto_select_instance(limit: int = 200) -> Optional[Tuple[str, Optional[int]]]:
    """Auto-select an instance from processed_trajs_pure (returns (iid, attempt)).
    No silent fallback: parse filename directly and return first candidate (iid_base, attempt).
    """
    files = sorted(PURE_DIR.glob('*_processed.json'))
    count = 0
    for fp in files:
        if count >= limit:
            break
        name = fp.name
        if not name.endswith('_processed.json'):
            continue
        iid_base, attempt = parse_processed_filename(name)
        return (iid_base, attempt)
    return None


def _list_all_cases(source_dir: Path) -> List[Path]:
    return sorted(source_dir.glob('*_processed.json'))


def _partition_cases(files: List[Path], shards: int, seed: int) -> List[List[Path]]:
    rng = random.Random(seed)
    shuffled = files[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    base = n // shards
    rem = n % shards
    parts: List[List[Path]] = []
    start = 0
    for i in range(shards):
        size = base + (1 if i < rem else 0)
        parts.append(shuffled[start:start + size])
        start += size
    return parts


def _write_shard_files(parts: List[List[Path]], seed: int) -> List[Path]:
    shard_root = ROOT / 'traj_compressed' / 'shards' / f'seed_{seed}'
    shard_root.mkdir(parents=True, exist_ok=True)
    out: List[Path] = []
    for i, lst in enumerate(parts, start=1):
        fp = shard_root / f'shard_{i}.txt'
        with fp.open('w', encoding='utf-8') as f:
            for p in lst:
                f.write(p.name + '\n')
        out.append(fp)
    return out


def _run_case_file(case_file: Path, batch_size: int, skip_existing: bool = False) -> Tuple[int, int]:
    """Execute cases in specified list sequentially. Return (success, fail) counts."""
    if not case_file.exists():
        print(f'[Error] case_file not found: {case_file}')
        return (0, 0)
    lines = [ln.strip() for ln in case_file.read_text(encoding='utf-8').splitlines() if ln.strip()]
    total = len(lines)
    successes = 0
    failures = 0
    print(f'[Batch] Total cases to process: {total} | case_file={case_file}')
    for idx, name in enumerate(lines, start=1):
        try:
            iid, attempt = parse_processed_filename(Path(name).name)
        except Exception as e:
            print(f"[Skip][{idx}/{total}] Bad filename '{name}': {e}")
            failures += 1
            continue
        print('=' * 80)
        print(f'[Case {idx}/{total}] Start → {iid} (attempt={attempt}) | batch_size={batch_size}')
        t0 = time.time()
        try:
            out_path = compress_traj(iid, batch_size=batch_size, attempt=attempt, skip_existing=skip_existing)
            dt = time.time() - t0
            # If skipped due to existing output, still treat as success for resume semantics
            if out_path.exists():
                print(f'[Done][{idx}/{total}] {iid} (attempt={attempt}) → {out_path} | elapsed: {dt:.1f}s')
            successes += 1
        except SystemExit as se:
            dt = time.time() - t0
            print(f'[Fail][{idx}/{total}] {iid} (attempt={attempt}) | system-exit: code={se.code} | elapsed: {dt:.1f}s')
            failures += 1
        except Exception as e:
            dt = time.time() - t0
            print(f'[Fail][{idx}/{total}] {iid} (attempt={attempt}) | error: {e} | elapsed: {dt:.1f}s')
            failures += 1
    print('=' * 80)
    print(f'[Summary] total={total} | success={successes} | fail={failures}')
    return (successes, failures)


def main():
    ap = argparse.ArgumentParser(description='Compress Agent trajectory (single or batch)')
    ap.add_argument('--config', required=False, default=str(CONFIG_PATH), help='Path to JSON config file')
    ap.add_argument('--instance_id', required=False, help='Target instance ID (overrides config)')
    ap.add_argument('--batch_size', type=int, required=False, help='Steps per batch (overrides config)')
    ap.add_argument('--attempt', type=int, required=False, help='Attempt number for processed traj (e.g., 1 or 2)')
    # Batch processing parameters
    ap.add_argument('--process_all', action='store_true', help='Process all cases in processed_trajs_pure with parallel shards')
    ap.add_argument('--seed', type=int, default=42, help='Deterministic shuffle seed when processing all')
    ap.add_argument('--shards', type=int, default=5, help='Number of parallel shards when processing all')
    ap.add_argument('--logs_dir', required=False, default=str(ROOT / 'traj_compressed' / 'parallel_logs'), help='Directory to store per-shard logs')
    ap.add_argument('--case_file', required=False, help='Run sequentially over listed cases (one filename per line, relative to processed_trajs_pure)')
    ap.add_argument('--skip_existing', action='store_true', help='Skip cases whose compressed output already exists (resume)')
    args = ap.parse_args()

    cfg = load_config(Path(args.config))
    batch_size = args.batch_size if args.batch_size is not None else int(cfg.get('batch_size', 10))

    # Prioritize case_file: for sequential execution in parallel shard subprocesses
    if args.case_file:
        _run_case_file(Path(args.case_file), batch_size=batch_size, skip_existing=args.skip_existing)
        return

    if args.process_all:
        # Execute all cases with parallel sharding
        files = _list_all_cases(PURE_DIR)
        parts = _partition_cases(files, shards=args.shards, seed=args.seed)
        shard_files = _write_shard_files(parts, seed=args.seed)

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
                '--batch_size', str(batch_size),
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

    instance_id = args.instance_id or cfg.get('instance_id')
    attempt = args.attempt if args.attempt is not None else (cfg.get('attempt') if 'attempt' in cfg else None)

    if not instance_id:
        sel = auto_select_instance()
        if sel is not None:
            instance_id, attempt = sel
        else:
            instance_id = 'instance_flipt-io__flipt-f1bc91a1b999656dbdb2495ccb57bf2105b84920'
            attempt = 1

    out_path = compress_traj(instance_id, batch_size=batch_size, attempt=attempt, skip_existing=args.skip_existing)
    print(str(out_path))


if __name__ == '__main__':
    main()
