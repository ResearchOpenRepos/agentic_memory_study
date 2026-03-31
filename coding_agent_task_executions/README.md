# Coding Agent Task Executions

Execution logs for RQ1 controlled experiments.

## Structure

```
coding_agent_task_executions/
├── result_with_memory/                    # With relevant memories
│   └── log/                               # Agent execution trajectories
└── result_without_memory_as_baseline/     # Without memory (baseline)
    └── log/                               # Agent execution trajectories
```

## Purpose

Controlled comparison of agent performance with/without memory. See paper §3.2 (RQ1).

**Interpretation**: Memory acts as **efficiency accelerator**, causing leftward shift in complexity distribution by helping agents avoid incorrect paths and redundant exploration. See paper §3.2 for detailed metrics.

## Configurations

### result_with_memory/
Agent receives relevant memories (from ground truth) in system prompt.

### result_without_memory_as_baseline/
Baseline: Agent operates without memory enhancement.

## Log Format

Each JSON log contains the following top-level keys:

**result_with_memory:**
```json
{
    "result": {"gen": "...", "val": "..."},
    "metrics": {"tot_step": 10, "cost_tokens": 1234, "...": "..."},
    "input": {"system_prompt": "...", "user_prompt": "...", "tools": [...], "instance_id": "..."},
    "messages": ["..."],
    "memories": ["..."]
}
```

**result_without_memory_as_baseline:**
```json
{
    "result": {"gen": "...", "val": "..."},
    "metrics": {"tot_step": 10, "cost_tokens": 1234, "...": "..."},
    "input": {"system_prompt": "...", "user_prompt": "...", "tools": [...], "instance_id": "..."},
    "messages": ["..."]
}
```

## Agent Design

Lightweight coding agent with three tools:
1. `str_replace_editor`: File operations
2. `bash`: Shell commands
3. `task_done`: Completion signal

See paper §3.1 for agent architecture details.
