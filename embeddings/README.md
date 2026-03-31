# Embeddings - Semantic Similarity

Embedding generation and similarity computation for RQ2 (§3.3) and RQ4 (§3.5).

## Structure

```
embeddings/
├── case_similarity/            # Similarity matrices per project
├── index/                      # Pre-computed embeddings (.npz)
├── problem_statements/         # Raw problem statement texts (.txt)
├── recall_result/              # Recall evaluation results
├── compute_case_similarity.py  # Compute similarities
└── recall.py                   # Evaluate recall
```

## Model

BGE-M3 (BAAI/bge-m3) for encoding problem statements and memory content.

## Scripts

### compute_case_similarity.py
Computes task-memory similarity matrices for semantic analysis (RQ2).

**Usage**:
```bash
python compute_case_similarity.py
```

**Output**: `case_similarity/<project>_similarities.json`

### recall.py
Evaluates embedding-based recall as baseline for retrieval strategies (RQ4).

**Usage**:
```bash
python recall.py
```

## File Formats

**Embeddings** (.npz):
```python
{
    'embedding': np.array([...]),
    'metadata': {...}
}
```

**Similarities** (.json):
```json
{
    "project": "owner/repo",
    "num_instances": 44,
    "num_pairs": 946,
    "similarities": [
        {
            "instance_1": "instance_...",
            "instance_2": "instance_...",
            "similarity": 0.535
        }
    ]
}
```
