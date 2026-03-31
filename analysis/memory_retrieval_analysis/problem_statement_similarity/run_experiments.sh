#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_SCRIPT="$SCRIPT_DIR/../evaluate_hybrid.py"

echo "======================================================================================================"
echo "Running PS Similarity Experiments (beta from 0.0 to 1.0, step 0.1)"
echo "======================================================================================================"
echo ""

for i in {0..10}; do
    beta=$(printf "%.1f" $(echo "scale=1; $i / 10" | bc -l))
    
    echo "======================================================================================================"
    echo "Experiment: beta = $beta"
    echo "======================================================================================================"
    echo ""
    
    echo "[1/2] Generating rankings with beta=$beta..."
    python "$SCRIPT_DIR/ps_similarity_hybrid.py" "$beta"
    
    if [ $? -ne 0 ]; then
        echo "Error: Failed to generate rankings for beta=$beta"
        exit 1
    fi
    
    echo ""
    echo "[2/2] Evaluating results for beta=$beta..."
    python "$EVAL_SCRIPT" "$SCRIPT_DIR/beta_$beta"
    
    if [ $? -ne 0 ]; then
        echo "Error: Failed to evaluate results for beta=$beta"
        exit 1
    fi
    
    echo ""
    echo "Completed: beta=$beta"
    echo ""
done

echo "======================================================================================================"
echo "All experiments completed successfully!"
echo "======================================================================================================"
echo ""
echo "Results saved in:"
for i in {0..10}; do
    beta=$(printf "%.1f" $(echo "scale=1; $i / 10" | bc -l))
    echo "  - $SCRIPT_DIR/beta_$beta/"
done
echo ""
echo "Summary of all results:"
echo "----------------------"
for i in {0..10}; do
    beta=$(printf "%.1f" $(echo "scale=1; $i / 10" | bc -l))
    eval_file="$SCRIPT_DIR/beta_$beta/ps_similarity_beta=${beta}_evaluation.json"
    if [ -f "$eval_file" ]; then
        mrr=$(python -c "import json; f=open('$eval_file'); d=json.load(f); print(f\"{d['metrics']['MRR']:.6f}\")")
        mean_rank=$(python -c "import json; f=open('$eval_file'); d=json.load(f); print(f\"{d['metrics']['MeanRank']:.2f}\")")
        echo "  beta=$beta: MRR=$mrr, MeanRank=$mean_rank"
    fi
done
