# Scripts

Data preprocessing utilities.

## Scripts

### add_source_iid.py
Adds source instance IDs to memory records.

**Usage**:
```bash
python add_source_iid.py
```

**Output**: `related_memories_with_source_iid.json`

### aggregate_predecessor_memories.py
Aggregates memories from predecessor tasks.

**Usage**:
```bash
python aggregate_predecessor_memories.py
```

**Output**: `predecessor_memories_by_project.json`, `predecessor_memories_by_project_with_iid.json`

### extract_related_memories.py
Extracts memories labeled as relevant.

**Usage**:
```bash
python extract_related_memories.py
```

**Output**: `related_memories_extracted.json`

### group_instances_by_project.py
Groups task instances by project.

**Usage**:
```bash
python group_instances_by_project.py
```

**Output**: `grouped_instances_by_project.json`
