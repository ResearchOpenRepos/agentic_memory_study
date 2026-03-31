# LLM Memory - Ground Truth Construction

LLM-assisted annotation for:
1. Memory relevance labeling (ground truth for RQ2, RQ3, RQ4)
2. Memory category classification (10-category taxonomy for RQ3)

## Structure

```
llm_memory/
├── relevant_memories_annotation_via_llm/  # LLM annotation results
│   ├── gpt5/                              # GPT-5 annotations
│   └── gemini3pro/                          # Gemini-3-Pro annotations
├── relevant_memories_human_check/         # Human-verified labels (ground truth)
├── memory_tags/                           # Category classification results
│   ├── voting_runs/                       # Individual classification runs
│   ├── final_results/                     # Voting-aggregated results
│   └── classify_with_voting.py            # Classification script
├── label_related_memory.py                # Relevance annotation via LLM
├── check_related_labels.py                # Validation
└── config.json                            # Configuration
```

## Relevance Annotation

### label_related_memory.py
Annotates which predecessor memories are relevant to each task using LLM.

**Usage**:
```bash
# Single instance
python label_related_memory.py --instance_id <instance_id>

# All instances with parallel shards
python label_related_memory.py --process_all --shards 5
```

**Output**: `relevant_memories_annotation_via_llm/gpt5/<instance_id>_related.json`

### Annotation Pipeline
Two LLMs (GPT-5 and Gemini-3-Pro) independently annotate each memory-task pair. Disagreements are flagged for human verification. The final human-verified labels are stored in `relevant_memories_human_check/`.

## Category Classification

### memory_tags/classify_with_voting.py
Classifies memories into 10 categories using voting mechanism.

**Categories**: API/Library, Architecture, Code Pattern, Configuration, Data Model, Error Handling, Performance, Security, Test Strategy, UI/UX, Others

**Usage**:
```bash
cd memory_tags
python classify_with_voting.py --project <project_name>
```

**Output**: `voting_runs/` (10 runs), `final_results/` (aggregated)
