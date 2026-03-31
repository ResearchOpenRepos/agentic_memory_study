#!/usr/bin/env python3
"""
Combine three heatmaps into a single vertical layout figure.

This script combines the comparison heatmaps from three memory eviction strategies:
1. Embedding + Age Penalty
2. Embedding + Problem Statement Similarity
3. Hybrid: Embedding + Age Penalty + PS Similarity
"""

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path

ROOT = Path(__file__).resolve().parent

age_penalty_img = ROOT / 'age_penalty' / 'comparison_heatmap.png'
ps_similarity_img = ROOT / 'problem_statement_similarity' / 'comparison_heatmap.png'
combine_three_img = ROOT / 'combine_three' / 'comparison_heatmap.png'

print("Loading heatmap images...")
img1 = mpimg.imread(str(age_penalty_img))
img2 = mpimg.imread(str(ps_similarity_img))
img3 = mpimg.imread(str(combine_three_img))

print("Creating horizontal layout...")
fig, axes = plt.subplots(1, 3, figsize=(36, 6))
plt.subplots_adjust(wspace=0.05)

axes[0].imshow(img1)
axes[0].axis('off')
axes[0].set_title('(a) Embedding + Age Penalty', fontsize=11, weight='bold', pad=4)

axes[1].imshow(img2)
axes[1].axis('off')
axes[1].set_title('(b) Embedding + Problem Statement Similarity', fontsize=11, weight='bold', pad=4)

axes[2].imshow(img3)
axes[2].axis('off')
axes[2].set_title('(c) Hybrid: Embedding + Age Penalty + PS Similarity', fontsize=11, weight='bold', pad=4)

output_file = ROOT / 'combined_heatmaps_horizontal.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Combined heatmap saved to: {output_file}")

plt.close()

print("\nDone!")
