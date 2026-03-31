#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_SCRIPT="$SCRIPT_DIR/../evaluate_hybrid.py"

echo "======================================================================================================"
echo "Running Age Penalty Experiments (alpha from 0.0 to 1.0, step 0.1)"
echo "======================================================================================================"
echo ""

for i in {0..10}; do
    alpha=$(printf "%.1f" $(echo "scale=1; $i / 10" | bc -l))
    
    echo "======================================================================================================"
    echo "Experiment: alpha = $alpha"
    echo "======================================================================================================"
    echo ""
    
    echo "[1/2] Generating rankings with alpha=$alpha..."
    python "$SCRIPT_DIR/age_penalty_optimized.py" "$alpha"
    
    if [ $? -ne 0 ]; then
        echo "Error: Failed to generate rankings for alpha=$alpha"
        exit 1
    fi
    
    echo ""
    echo "[2/2] Evaluating results for alpha=$alpha..."
    python "$EVAL_SCRIPT" "$SCRIPT_DIR/alpha_$alpha"
    
    if [ $? -ne 0 ]; then
        echo "Error: Failed to evaluate results for alpha=$alpha"
        exit 1
    fi
    
    echo ""
    echo "Completed: alpha=$alpha"
    echo ""
done

echo "======================================================================================================"
echo "All experiments completed successfully!"
echo "======================================================================================================"
echo ""
echo "Results saved in:"
for i in {0..10}; do
    alpha=$(printf "%.1f" $(echo "scale=1; $i / 10" | bc -l))
    echo "  - $SCRIPT_DIR/alpha_$alpha/"
done
echo ""
echo "Summary of all results:"
echo "----------------------"
for i in {0..10}; do
    alpha=$(printf "%.1f" $(echo "scale=1; $i / 10" | bc -l))
    eval_file="$SCRIPT_DIR/alpha_$alpha/age_penalty_alpha=${alpha}_evaluation.json"
    if [ -f "$eval_file" ]; then
        mrr=$(python -c "import json; f=open('$eval_file'); d=json.load(f); print(f\"{d['metrics']['MRR']:.6f}\")")
        mean_rank=$(python -c "import json; f=open('$eval_file'); d=json.load(f); print(f\"{d['metrics']['MeanRank']:.2f}\")")
        echo "  alpha=$alpha: MRR=$mrr, MeanRank=$mean_rank"
    fi
done
