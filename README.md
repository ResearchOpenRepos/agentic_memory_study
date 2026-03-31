# What Makes Memories Matter: An Empirical Study of Agentic Memory in LLM-based Software Engineering

## Overview

This repository provides:
- Analysis scripts for four research questions (RQ1-RQ4)
- Experimental data and execution logs
- Ground truth relevance labels
- Figures and results supporting paper claims

---

## Supplementary Materials

Due to space constraints in the paper, we provide detailed definitions here for reference.

### Memory Category Taxonomy

Our 10-category taxonomy for classifying memories (see paper §3.4):

| ID | Category | Definition |
|:--:|:---------|:-----------|
| 1 | **API Contract & Interface** | Function signatures, method behaviors, interface contracts, return value rules |
| 2 | **Implementation Pattern** | Specific implementation strategies, algorithm logic, data processing workflows |
| 3 | **Architectural Rule** | Design principles, module interaction rules, system constraints |
| 4 | **Data Flow & State Management** | State transitions, data passing paths, configuration dependencies |
| 5 | **Error Handling & Edge Case** | Exception handling strategies, boundary conditions, special case handling |
| 6 | **Test Strategy** | Testing methods, test locations, verification strategies |
| 7 | **Domain Logic** | Business rules, domain-specific processing logic |
| 8 | **Integration Point** | Inter-module collaboration, external dependency usage, component connections |
| 9 | **UI/UX Convention** | User interface behaviors, display rules, user experience conventions |
| 10 | **Performance & Optimization** | Performance optimization strategies, resource management, efficiency improvements |
| 11 | **Others** | Memories that do not fit into any of the above predefined categories |

### Evaluation Metrics

We use seven standard information retrieval metrics (see paper §3.5). In the following definitions:
- *Q*: set of all queries (tasks)
- *Retrieved@K(q)*: top-K memories retrieved for query *q*
- *Relevant(q)*: ground-truth relevant memories for query *q*
- *K*: cutoff threshold

**HitRate@K**: Fraction of queries with at least one relevant memory in top-K results.
```
HitRate@K = |{q : |Retrieved@K(q) ∩ Relevant(q)| ≥ 1}| / |Q|
```
Range: [0, 1], higher is better.

**Precision@K**: Fraction of retrieved memories that are actually relevant, averaged across queries.
```
Precision@K = (1/|Q|) Σ |Retrieved@K(q) ∩ Relevant(q)| / K
```
Range: [0, 1], higher is better.

**Recall@K**: Fraction of relevant memories captured within top-K, averaged across queries.
```
Recall@K = (1/|Q|) Σ |Retrieved@K(q) ∩ Relevant(q)| / |Relevant(q)|
```
Range: [0, 1], higher is better.

**MAP@K** (Mean Average Precision): Precision at each relevant position within top-K, averaged across queries.
```
MAP@K = (1/|Q|) Σ (1/|Relevant(q)|) Σ Precision@k(q) · rel(k)
```
where rel(k)=1 if k-th result is relevant, 0 otherwise. Evaluates both ranking quality and recall. Range: [0, 1], higher is better.

**NDCG@K** (Normalized Discounted Cumulative Gain): Ranking quality with position-based discounting.
```
NDCG@K = DCG@K / IDCG@K
DCG@K = Σ rel_k / log₂(k+1)
IDCG@K = Σ rel*_k / log₂(k+1)  (ideal ranking)
```
Uses binary relevance (rel_k ∈ {0, 1}). Emphasizes top positions through logarithmic decay. Range: [0, 1], higher is better.

**MRR** (Mean Reciprocal Rank): Average of reciprocal ranks of first relevant memory.
```
MRR = (1/|Q|) Σ 1/rank_q
```
Range: [0, 1], higher is better.

**Mean Rank**: Average rank position of first relevant memory.
```
Mean Rank = (1/|Q|) Σ rank_q
```
Lower is better.

---

## Repository Structure

```
.
├── analysis/                       # Analysis scripts (RQ1-RQ4)
├── coding_agent_task_executions/   # Execution logs with/without memory
├── embeddings/                     # Embedding computation
├── llm/                            # LLM client
├── llm_memory/                     # Ground truth annotation (relevance + category)
├── memory/                         # Memory production and storage
├── scripts/                        # Data preprocessing
├── traj_compressed/                # Trajectory compression
├── PROMPTS.md                      # LLM prompt design guide
└── requirements.txt                # Dependencies
```

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Dependencies

- Python 3.8+
- Core: numpy, pandas, matplotlib, seaborn, scipy
- ML/Embeddings: FlagEmbedding
- LLM: openai
- Utilities: tqdm

### Configuration

LLM API credentials should be configured in `llm/llm_client.py` (credentials are hidden in this repository).

## Key Research Questions

### RQ1: Overall Effectiveness
**Do memory mechanisms provide tangible benefits?**
- Memory improves task success while reducing computational costs
- Acts as an **efficiency accelerator** causing leftward shift in complexity distribution
- Benefits are complexity-dependent, with peak advantages for moderate-complexity tasks

### RQ2: Relevance Characteristics
**What distinguishes relevant memories from irrelevant ones?**
- **Temporal**: Strong recency bias with notable long tail
- **Structural**: Higher file overlap rates and Jaccard similarity in relevant memories
- **Semantic**: Monotonic correlation between problem statement similarity and relevance

### RQ3: Production-Usage Dynamics
**How do memory production patterns relate to actual usage?**
- **Quantity-utility disconnect**: Production count shows virtually no correlation with usage
- **Memory generation trap**: Systems produce what is easy to extract rather than what is valuable
- Utilization rates span wide range across memory categories

### RQ4: Retrieval Strategies
**Can feature-based retrieval outperform embedding-only baselines?**
- Hybrid approach (embedding + age penalty + problem statement similarity) substantially outperforms baselines
- Ablation confirms complementary effects between temporal and semantic signals

## Prompt Design

All LLM prompts (trajectory compression, relevance annotation, category classification) are documented in [PROMPTS.md](PROMPTS.md) with direct links to source code locations.

## Dataset

SWE-Bench Pro public set. See paper for details.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

This research artifact is provided for academic review and research purposes.
