# Memory - Production and Storage

Memory extraction from agent trajectories and metadata processing.

## Structure

```
memory/
├── memory_bugfix_0109/              # Raw produced memories (JSON)
├── memory_bugfix_0109_with_ids/     # Memories with assigned IDs
├── processed_trajs_pure/            # Processed trajectories
├── add_memory_ids.py                # Assign memory IDs
├── extract_instance_project_map.py  # Instance-project mapping
├── extract_modified_files.py        # File modification extraction
├── organize_memories_by_project.py  # Group memories by project
├── instance_to_project_map.json     # Instance-to-project mapping
├── modified_files_by_instance.json  # Modified files per instance
├── memories_by_project.json         # Memories grouped by project
├── swebenchpro_metadata.csv         # SWE-Bench Pro metadata
└── instance_git_info.pkl            # Git info per instance
```

## Memory Production

**Source**: Agent execution trajectories from successful tasks

**Process**: LLM-based extraction focusing on generalizable patterns

**Format** (`memory_bugfix_0109/`):
```json
[
    {
        "title": "Concise summary",
        "content": "Detailed transferable knowledge"
    }
]
```

**Format with IDs** (`memory_bugfix_0109_with_ids/`):
```json
[
    {
        "memory_id": 1,
        "title": "Concise summary",
        "content": "Detailed transferable knowledge"
    }
]
```

## Scripts

### extract_instance_project_map.py
Creates instance-to-project mapping.

**Usage**:
```bash
python extract_instance_project_map.py
```

**Output**: `instance_to_project_map.json`

### extract_modified_files.py
Extracts modified files from trajectories.

**Usage**:
```bash
python extract_modified_files.py
```

### add_memory_ids.py
Assigns unique IDs to memories.

**Usage**:
```bash
python add_memory_ids.py
```
