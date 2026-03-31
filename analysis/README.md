# Analysis

Analysis scripts and results for RQ1-RQ4.

## Structure

```
analysis/
├── benchmark_stats/                        # Dataset statistics
├── coding_agent_memory_impact/             # RQ1: Overall effectiveness
├── comprehensive_memory_analysis/          # RQ3: Memory category analysis
├── file_overlap_analysis/                  # RQ2: Structural relevance (file overlap)
├── jaccard_similarity_analysis/            # RQ2: Structural relevance (Jaccard)
├── memory_retrieval_analysis/              # RQ4: Retrieval strategies
├── memory_production_usage_correlation/    # RQ3: Production-usage correlation
├── similarity_memory_correlation_combined/ # RQ2: Semantic relevance
├── temporal_distribution/                  # RQ2: Temporal relevance
├── embedding_ranking.py                    # Embedding-based ranking
└── embedding_ranking_result.json           # Embedding ranking results
```

## RQ1: Overall Effectiveness

**Directory**: `coding_agent_memory_impact/`

**Script**: `analyze_coding_agent_tasks.py`

**Output**: `paper_figure_memory_impact.png`, `memory_impact_statistics.txt`

## RQ2: Relevance Characteristics

### Temporal Analysis
**Directory**: `temporal_distribution/`

**Scripts**:
- `analyze_temporal_distribution.py` — Temporal distribution analysis and visualization
- `compute_recency_ratio.py` — Recency ratio computation (Table 3)

**Output**: `advanced_temporal_distribution.png`, `temporal_distribution_statistics.txt`, `recency_ratio_statistics.txt`

### Structural Analysis (File Overlap)
**Directory**: `file_overlap_analysis/`

**Script**: `generate_file_overlap_comparison.py`

**Output**: `summary_all_analyses.txt` (The paper presents this data as Table 4)

### Structural Analysis (Jaccard Similarity)
**Directory**: `jaccard_similarity_analysis/`

**Script**: `analyze_jaccard_similarity.py`

**Output**: `jaccard_similarity_statistics.txt` (The paper presents this data as Table 5)

### Semantic Analysis
**Directory**: `similarity_memory_correlation_combined/`

**Script**: `create_combined_visualization.py`

**Output**: `heatmap_all_projects_ratios.png`, `similarity_memory_statistics.txt`

## RQ3: Production-Usage Dynamics

### Quantity-Utility Correlation
**Directory**: `memory_production_usage_correlation/`

**Script**: `analyze_memory_production_usage_correlation.py`

**Output**: `correlation_statistics.txt` (The paper presents this data as Table 7)

### Category Analysis
**Directory**: `comprehensive_memory_analysis/`

**Script**: `analyze_comprehensive.py`

**Output**: `memory_stats_dual_axis.png`, `memory_stats_summary.txt`

## RQ4: Retrieval Strategies

**Directory**: `memory_retrieval_analysis/`

**Subdirectories**:
- `age_penalty/`: Age penalty experiments (α ∈ [0.0, 1.0])
- `problem_statement_similarity/`: PS similarity experiments (β ∈ [0.0, 1.0])
- `combine_three/`: Hybrid experiments (α, β combinations)

**Scripts**: `age_penalty_optimized.py`, `ps_similarity_hybrid.py`, `hybrid_three_factors.py`, `evaluate_hybrid.py`

**Output**: `combined_heatmaps_horizontal.png`, comparison CSVs

## Running Analyses

Each subdirectory contains self-contained scripts. Example:

```bash
cd coding_agent_memory_impact
python analyze_coding_agent_tasks.py
```

For retrieval experiments:

```bash
cd memory_retrieval_analysis/age_penalty
bash run_experiments.sh
```
