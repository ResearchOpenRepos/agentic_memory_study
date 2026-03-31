#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_SCRIPT="$SCRIPT_DIR/../evaluate_hybrid.py"

echo "======================================================================================================"
echo "Running Three-Factor Hybrid Experiments"
echo "Grid Search: alpha=[0.0, 0.2, 0.3] x beta=[0.0, 0.5, 0.6]"
echo "======================================================================================================"
echo ""

# Based on previous experiments:
# - Age Penalty: alpha=0.2-0.3 optimal
# - PS Similarity: beta=0.5-0.6 optimal

alphas=(0.0 0.2 0.3)
betas=(0.0 0.5 0.6)

total_experiments=$((${#alphas[@]} * ${#betas[@]}))
current=0

for alpha in "${alphas[@]}"; do
    for beta in "${betas[@]}"; do
        current=$((current + 1))
        
        echo "======================================================================================================"
        echo "Experiment $current/$total_experiments: alpha=$alpha, beta=$beta"
        echo "======================================================================================================"
        echo ""
        
        echo "[1/2] Generating rankings with alpha=$alpha, beta=$beta..."
        python "$SCRIPT_DIR/hybrid_three_factors.py" "$alpha" "$beta"
        
        if [ $? -ne 0 ]; then
            echo "Error: Failed to generate rankings for alpha=$alpha, beta=$beta"
            exit 1
        fi
        
        echo ""
        echo "[2/2] Evaluating results for alpha=$alpha, beta=$beta..."
        python "$EVAL_SCRIPT" "$SCRIPT_DIR/alpha_${alpha}_beta_${beta}"
        
        if [ $? -ne 0 ]; then
            echo "Error: Failed to evaluate results for alpha=$alpha, beta=$beta"
            exit 1
        fi
        
        echo ""
        echo "Completed: alpha=$alpha, beta=$beta"
        echo ""
    done
done

echo "======================================================================================================"
echo "All experiments completed successfully!"
echo "======================================================================================================"
echo ""
echo "Results saved in:"
for alpha in "${alphas[@]}"; do
    for beta in "${betas[@]}"; do
        echo "  - $SCRIPT_DIR/alpha_${alpha}_beta_${beta}/"
    done
done
echo ""
echo "Summary of all results:"
echo "----------------------"
printf "%-10s %-10s %-12s %-12s\n" "Alpha" "Beta" "MRR" "MeanRank"
echo "----------------------------------------------"
for alpha in "${alphas[@]}"; do
    for beta in "${betas[@]}"; do
        eval_file="$SCRIPT_DIR/alpha_${alpha}_beta_${beta}/hybrid_three_alpha=${alpha}_beta=${beta}_evaluation.json"
        if [ -f "$eval_file" ]; then
            mrr=$(python -c "import json; f=open('$eval_file'); d=json.load(f); print(f\"{d['metrics']['MRR']:.6f}\")")
            mean_rank=$(python -c "import json; f=open('$eval_file'); d=json.load(f); print(f\"{d['metrics']['MeanRank']:.2f}\")")
            printf "%-10s %-10s %-12s %-12s\n" "$alpha" "$beta" "$mrr" "$mean_rank"
        fi
    done
done
