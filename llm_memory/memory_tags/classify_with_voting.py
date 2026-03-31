#!/usr/bin/env python3
"""
Classify memories with voting mechanism for stability.
Each project is classified multiple times (default 10), and the final category
for each memory is determined by majority voting.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.llm_client import LLMClient

MEMORIES_BY_PROJECT = ROOT / 'memory' / 'memories_by_project.json'
OUT_DIR = ROOT / 'llm_memory' / 'memory_tags'
RUNS_DIR = OUT_DIR / 'voting_runs'
FINAL_DIR = OUT_DIR / 'final_results'
CONFIG_PATH = ROOT / 'llm_memory' / 'memory_tags' / 'config.json'

SYSTEM_PROMPT = """
<task>
You are a memory classification system for LLM-based coding agents. Your task is to classify each memory into one of 10 predefined categories based on its content and purpose.
</task>

<categories>
## 1. API Contract & Interface
**Definition**: Function signatures, method behaviors, interface contracts, return value rules.
**Classification Criteria**: Describes "what function/method does what, accepts what parameters, returns what."

## 2. Implementation Pattern
**Definition**: Specific implementation strategies, algorithm logic, data processing workflows.
**Classification Criteria**: Describes "how to implement a feature with specific steps or logic."

## 3. Architectural Rule
**Definition**: Design principles, module interaction rules, system constraints.
**Classification Criteria**: Describes "design rules or architectural constraints that must/should be followed."

## 4. Data Flow & State Management
**Definition**: State transitions, data passing paths, configuration dependencies.
**Classification Criteria**: Describes "how data/state flows and changes through the system."

## 5. Error Handling & Edge Case
**Definition**: Exception handling strategies, boundary conditions, special case handling.
**Classification Criteria**: Describes "how to behave under exceptional/special circumstances."

## 6. Test Strategy
**Definition**: Testing methods, test locations, verification strategies.
**Classification Criteria**: Describes "how to test or verify a feature."

## 7. Domain Logic
**Definition**: Business rules, domain-specific processing logic.
**Classification Criteria**: Describes "specialized handling rules for specific business scenarios."

## 8. Integration Point
**Definition**: Inter-module collaboration, external dependency usage, component connection methods.
**Classification Criteria**: Describes "how different components/modules/systems work together."

## 9. UI/UX Convention
**Definition**: User interface behaviors, display rules, user experience conventions.
**Classification Criteria**: Describes "user-visible behaviors or display logic."

## 10. Performance & Optimization
**Definition**: Performance optimization strategies, resource management, efficiency improvements.
**Classification Criteria**: Describes "specific practices taken for performance/efficiency."
</categories>

<classification_guidelines>
1. Read each memory's title and content carefully
2. Identify the PRIMARY purpose and knowledge type of the memory
3. Match it to the MOST APPROPRIATE category (1-10)
4. If a memory truly does not fit any of the 10 categories, use -1
5. Be precise: choose the category that best captures the memory's main focus
6. When uncertain between two categories, choose the one that represents the memory's primary intent
</classification_guidelines>

<decision_tree>
To help you classify each memory more easily and consistently, use this decision tree:

**Step-by-step classification logic:**

1. Is the subject about testing? → **6. Test Strategy**
2. Is the subject about user-visible behavior? → **9. UI/UX Convention**
3. Does it describe exceptions/special circumstances? → **5. Error Handling & Edge Case**
4. Does it describe function/method signatures and direct behaviors? → **1. API Contract & Interface**
5. Does it describe specific algorithms/implementation steps? → **2. Implementation Pattern**
6. Does it describe principles/constraints that must be followed? → **3. Architectural Rule**
7. Does it describe how state/configuration affects the system? → **4. Data Flow & State Management**
8. Does it describe domain-specific business rules? → **7. Domain Logic**
9. Does it describe how different components collaborate? → **8. Integration Point**
10. Is it about performance/optimization? → **10. Performance & Optimization**

**Note**: Apply the decision tree in order. The first matching condition determines the category. This ensures mutual exclusivity and consistency across classifications.
</decision_tree>

<output_format>
Return a JSON array with this exact structure:

[
  {
    "memory_id": 1,
    "title": "System tags enforced via config",
    "category": 2
  },
  {
    "memory_id": 2,
    "title": "Database connection pooling",
    "category": 5
  }
]

**Requirements**:
- Valid JSON only (no markdown, no extra text)
- One entry per memory in input order
- Include memory_id, title, and category for each memory
- category: integer from 1-10, or -1 if none fit
- title: copy the exact title from the input memory
- Include all memories from the input batch
</output_format>
"""


def load_memories_by_project() -> Dict[str, List[Dict[str, Any]]]:
    """Load the memories organized by project."""
    if not MEMORIES_BY_PROJECT.exists():
        raise FileNotFoundError(f'Memories file not found: {MEMORIES_BY_PROJECT}')
    return json.loads(MEMORIES_BY_PROJECT.read_text(encoding='utf-8'))


def try_parse_json_array(text: str) -> List[Dict[str, Any]]:
    """Try to parse JSON array from LLM response, handling markdown code blocks."""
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


def classify_project_once(
    project: str,
    memories: List[Dict[str, Any]],
    run_id: int,
    mems_per_batch: int = 30
) -> Dict[int, int]:
    """
    Classify all memories for a single project in one run.
    
    Returns:
        Dict mapping memory_id to category
    """
    client = LLMClient()
    classifications: Dict[int, int] = {}
    
    total = len(memories)
    start = 0
    
    while start < total:
        end = min(start + mems_per_batch, total)
        window = memories[start:end]
        
        mem_block = json.dumps(window, ensure_ascii=False, indent=2)
        
        user_prompt = (
            f"## Project: {project}\n\n"
            f"Classify the following memories into categories 1-10 (or -1 if none fit):\n\n"
            f"{mem_block}\n\n"
            "Return ONLY a JSON array. Each object must include: memory_id, title, and category."
        )
        
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': user_prompt},
        ]
        
        try:
            resp = client.create_chat_completion(messages)
            content = resp['choices'][0]['message']['content']
        except Exception as e:
            print(f"[Error] Run {run_id} | Batch {start}-{end} | {e}")
            start = end
            continue
        
        rows = try_parse_json_array(content)
        for r in rows:
            try:
                mid = int(r.get('memory_id'))
                cat = int(r.get('category', -1))
                classifications[mid] = cat
            except Exception:
                continue
        
        start = end
    
    return classifications


def classify_project_with_voting(
    project: str,
    memories: List[Dict[str, Any]],
    num_runs: int = 10,
    mems_per_batch: int = 30,
    resume: bool = True
) -> Dict[str, Any]:
    """
    Classify a project multiple times and use voting to determine final categories.
    
    Args:
        project: Project name
        memories: List of memories to classify
        num_runs: Number of classification runs (default 10)
        mems_per_batch: Batch size for LLM calls
    
    Returns:
        Dict with voting results and final classifications
    """
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"[Project] {project}")
    print(f"  Memories: {len(memories)} | Runs: {num_runs} | Batch size: {mems_per_batch}")
    print(f"{'='*80}")
    
    all_runs: List[Dict[int, int]] = []
    existing_run_ids = set()
    for run_id in range(1, num_runs + 1):
        run_file = RUNS_DIR / f"{project.replace('/', '__')}_run{run_id}.json"
        if run_file.exists():
            try:
                data = json.loads(run_file.read_text(encoding='utf-8'))
                if isinstance(data, dict):
                    all_runs.append({int(k): int(v) for k, v in data.items()})
                    existing_run_ids.add(run_id)
            except Exception:
                pass
    if existing_run_ids:
        print(f"  Resuming | Found existing runs: {sorted(existing_run_ids)}")
    
    for run_id in range(1, num_runs + 1):
        if resume and run_id in existing_run_ids:
            print(f"  Run {run_id}/{num_runs}... Skip (existing)")
            continue
        print(f"  Run {run_id}/{num_runs}...", end=' ', flush=True)
        t0 = time.time()
        
        classifications = classify_project_once(project, memories, run_id, mems_per_batch)
        all_runs.append(classifications)
        
        dt = time.time() - t0
        print(f"Done ({dt:.1f}s) | Classified: {len(classifications)}/{len(memories)}")
        
        run_file = RUNS_DIR / f"{project.replace('/', '__')}_run{run_id}.json"
        run_file.write_text(json.dumps(classifications, ensure_ascii=False, indent=2), encoding='utf-8')
    
    votes_by_memory: Dict[int, List[int]] = defaultdict(list)
    for run_result in all_runs:
        for mid, cat in run_result.items():
            votes_by_memory[mid].append(cat)
    
    final_labels = []
    voting_details = []
    
    for mem in memories:
        mid = mem.get('memory_id')
        votes = votes_by_memory.get(mid, [])
        
        if votes:
            vote_counts = Counter(votes)
            final_category, count = vote_counts.most_common(1)[0]
            confidence = count / len(votes) if votes else 0.0
        else:
            final_category = -1
            confidence = 0.0
            vote_counts = Counter()
        
        final_labels.append({
            'memory_id': mid,
            'title': mem.get('title', ''),
            'category': final_category,
            'confidence': round(confidence, 3),
            'votes': dict(vote_counts)
        })
        
        voting_details.append({
            'memory_id': mid,
            'all_votes': votes,
            'vote_distribution': dict(vote_counts),
            'final_category': final_category,
            'confidence': round(confidence, 3)
        })
    
    result = {
        'project': project,
        'total_memories': len(memories),
        'num_runs': num_runs,
        'mems_per_batch': mems_per_batch,
        'labels': final_labels,
        'voting_details': voting_details
    }
    
    return result


def process_single_project(args: Tuple[str, List[Dict[str, Any]], int, int]) -> Tuple[str, Dict[str, Any], bool]:
    """
    Worker function for parallel processing.
    
    Args:
        args: (project_name, memories, num_runs, mems_per_batch)
    
    Returns:
        (project_name, result_dict, success)
    """
    project, memories, num_runs, mems_per_batch = args
    try:
        result = classify_project_with_voting(project, memories, num_runs, mems_per_batch)
        return project, result, True
    except Exception as e:
        print(f"\n[Error] {project} | {e}")
        import traceback
        traceback.print_exc()
        return project, {}, False


def main():
    ap = argparse.ArgumentParser(description='Classify memories with voting mechanism')
    ap.add_argument('--config', required=False, default=str(CONFIG_PATH), help='Path to JSON config file')
    ap.add_argument('--project', required=False, help='Target project name (single project mode)')
    ap.add_argument('--num_runs', type=int, default=10, help='Number of classification runs per project')
    ap.add_argument('--mems_per_batch', type=int, default=30, help='Memory candidates per batch')
    ap.add_argument('--parallel', type=int, default=4, help='Number of parallel workers')
    ap.add_argument('--process_all', action='store_true', help='Process all projects in parallel')
    ap.add_argument('--resume', action='store_true', help='Resume from existing intermediate results')
    args = ap.parse_args()
    
    def load_config(p: Path) -> Dict[str, Any]:
        try:
            return json.loads(p.read_text(encoding='utf-8'))
        except Exception:
            return {}
    
    cfg = load_config(Path(args.config))
    num_runs = args.num_runs
    mems_per_batch = args.mems_per_batch
    parallel = args.parallel
    project_name = args.project if args.project is not None else cfg.get('project')
    
    memories_data = load_memories_by_project()
    
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    
    if args.process_all:
        print(f"\n{'='*80}")
        print(f"[ProcessAll] Starting parallel classification")
        print(f"  Total projects: {len(memories_data)}")
        print(f"  Runs per project: {num_runs}")
        print(f"  Parallel workers: {parallel}")
        print(f"  Batch size: {mems_per_batch}")
        print(f"{'='*80}\n")
        
        tasks = []
        for proj, mems in sorted(memories_data.items()):
            if args.resume:
                existing = []
                for run_id in range(1, num_runs + 1):
                    run_file = RUNS_DIR / f"{proj.replace('/', '__')}_run{run_id}.json"
                    if run_file.exists():
                        existing.append(run_id)
                final_file = FINAL_DIR / f'{proj.replace("/", "__")}_final.json'
                if len(existing) >= num_runs and final_file.exists():
                    continue
            tasks.append((proj, mems, num_runs, mems_per_batch))
        
        all_results = {}
        success_count = 0
        error_count = 0
        
        with ProcessPoolExecutor(max_workers=parallel) as executor:
            futures = {executor.submit(process_single_project, task): task[0] for task in tasks}
            
            for future in as_completed(futures):
                project = futures[future]
                try:
                    proj_name, result, success = future.result()
                    if success:
                        all_results[proj_name] = result
                        success_count += 1
                        print(f"\n[Done] {proj_name} | {success_count}/{len(tasks)} completed")
                        
                        output_file = FINAL_DIR / f'{proj_name.replace("/", "__")}_final.json'
                        output_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
                    else:
                        error_count += 1
                        print(f"\n[Failed] {proj_name}")
                except Exception as e:
                    error_count += 1
                    print(f"\n[Error] {project} | {e}")
        
        summary_file = FINAL_DIR / 'all_projects_final.json'
        summary_file.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding='utf-8')
        
        print(f"\n{'='*80}")
        print(f"[Summary]")
        print(f"  Total: {len(tasks)} | Success: {success_count} | Failed: {error_count}")
        print(f"  Output: {summary_file}")
        print(f"{'='*80}\n")
        return
    
    if not project_name:
        print('[Error] project name is required (via --project or config)')
        sys.exit(2)
    
    if project_name not in memories_data:
        print(f'[Error] Project not found: {project_name}')
        print(f'Available projects: {", ".join(sorted(memories_data.keys()))}')
        sys.exit(2)
    
    memories = memories_data[project_name]
    result = classify_project_with_voting(project_name, memories, num_runs, mems_per_batch, resume=args.resume)
    
    output_file = FINAL_DIR / f'{project_name.replace("/", "__")}_final.json'
    output_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    
    print(f"\n{'='*80}")
    print(f"[Summary] {project_name}")
    print(f"  Total memories: {result['total_memories']}")
    print(f"  Runs: {result['num_runs']}")
    print(f"  Output: {output_file}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
