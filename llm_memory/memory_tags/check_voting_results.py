#!/usr/bin/env python3
"""
Check and analyze voting results from classify_with_voting.py
"""
import argparse
import json
from pathlib import Path
from collections import defaultdict

OUT_DIR = Path(__file__).parent
FINAL_DIR = OUT_DIR / 'final_results'

CATEGORY_NAMES = {
    1: 'API Contract & Interface',
    2: 'Implementation Pattern',
    3: 'Architectural Rule',
    4: 'Data Flow & State Management',
    5: 'Error Handling & Edge Case',
    6: 'Test Strategy',
    7: 'Domain Logic',
    8: 'Integration Point',
    9: 'UI/UX Convention',
    10: 'Performance & Optimization',
    -1: 'Other (uncategorized)'
}


def analyze_voting_result(filepath: Path):
    """Analyze a single project's voting results."""
    data = json.loads(filepath.read_text(encoding='utf-8'))
    
    print(f"\n{'='*80}")
    print(f"Project: {data['project']}")
    print(f"Total memories: {data['total_memories']}")
    print(f"Number of runs: {data['num_runs']}")
    print(f"{'='*80}")
    
    categories = defaultdict(int)
    confidence_ranges = {
        'perfect': 0,
        'high': 0,
        'medium': 0,
        'low': 0
    }
    
    for label in data['labels']:
        cat = label['category']
        conf = label['confidence']
        categories[cat] += 1
        
        if conf == 1.0:
            confidence_ranges['perfect'] += 1
        elif conf >= 0.8:
            confidence_ranges['high'] += 1
        elif conf >= 0.6:
            confidence_ranges['medium'] += 1
        else:
            confidence_ranges['low'] += 1
    
    print("\nCategory distribution:")
    for cat in sorted(categories.keys()):
        count = categories[cat]
        pct = count / data['total_memories'] * 100
        cat_name = CATEGORY_NAMES.get(cat, f'Unknown ({cat})')
        print(f"  {cat:2d}. {cat_name:35s}: {count:3d} ({pct:5.1f}%)")
    
    print(f"\nConfidence distribution:")
    print(f"  Perfect (1.0):      {confidence_ranges['perfect']:3d} ({confidence_ranges['perfect']/data['total_memories']*100:5.1f}%)")
    print(f"  High (0.8-0.99):    {confidence_ranges['high']:3d} ({confidence_ranges['high']/data['total_memories']*100:5.1f}%)")
    print(f"  Medium (0.6-0.79):  {confidence_ranges['medium']:3d} ({confidence_ranges['medium']/data['total_memories']*100:5.1f}%)")
    print(f"  Low (<0.6):         {confidence_ranges['low']:3d} ({confidence_ranges['low']/data['total_memories']*100:5.1f}%)")
    
    low_confidence = [
        (label['memory_id'], label['title'], label['category'], label['confidence'], label['votes'])
        for label in data['labels']
        if label['confidence'] < 0.6
    ]
    
    if low_confidence:
        print(f"\nLow confidence memories ({len(low_confidence)}):")
        for mid, title, cat, conf, votes in low_confidence[:10]:
            cat_name = CATEGORY_NAMES.get(cat, f'Unknown ({cat})')
            print(f"  [{mid:3d}] {title[:50]:50s} | Cat: {cat} ({cat_name[:20]:20s}) | Conf: {conf:.3f} | Votes: {votes}")
        if len(low_confidence) > 10:
            print(f"  ... and {len(low_confidence) - 10} more")
    
    memory_id_check = True
    expected_ids = list(range(1, data['total_memories'] + 1))
    actual_ids = [label['memory_id'] for label in data['labels']]
    if actual_ids != expected_ids:
        memory_id_check = False
        print(f"\n✗ WARNING: memory_id sequence is not strictly increasing from 1 to {data['total_memories']}")
    else:
        print(f"\n✓ memory_id sequence is valid (1 to {data['total_memories']})")
    
    return memory_id_check


def analyze_all_projects():
    """Analyze all projects from the summary file."""
    summary_file = FINAL_DIR / 'all_projects_final.json'
    if not summary_file.exists():
        print(f"Error: {summary_file} not found")
        return
    
    data = json.loads(summary_file.read_text(encoding='utf-8'))
    
    print(f"\n{'='*80}")
    print(f"ALL PROJECTS VOTING SUMMARY")
    print(f"{'='*80}")
    
    total_memories = 0
    global_categories = defaultdict(int)
    global_confidence = {
        'perfect': 0,
        'high': 0,
        'medium': 0,
        'low': 0
    }
    
    for project, proj_data in sorted(data.items()):
        total_memories += proj_data['total_memories']
        
        for label in proj_data['labels']:
            cat = label['category']
            conf = label['confidence']
            global_categories[cat] += 1
            
            if conf == 1.0:
                global_confidence['perfect'] += 1
            elif conf >= 0.8:
                global_confidence['high'] += 1
            elif conf >= 0.6:
                global_confidence['medium'] += 1
            else:
                global_confidence['low'] += 1
    
    print(f"\nTotal projects: {len(data)}")
    print(f"Total memories: {total_memories}")
    
    print(f"\nGlobal category distribution:")
    for cat in sorted(global_categories.keys()):
        count = global_categories[cat]
        pct = count / total_memories * 100
        cat_name = CATEGORY_NAMES.get(cat, f'Unknown ({cat})')
        print(f"  {cat:2d}. {cat_name:35s}: {count:4d} ({pct:5.1f}%)")
    
    print(f"\nGlobal confidence distribution:")
    print(f"  Perfect (1.0):      {global_confidence['perfect']:4d} ({global_confidence['perfect']/total_memories*100:5.1f}%)")
    print(f"  High (0.8-0.99):    {global_confidence['high']:4d} ({global_confidence['high']/total_memories*100:5.1f}%)")
    print(f"  Medium (0.6-0.79):  {global_confidence['medium']:4d} ({global_confidence['medium']/total_memories*100:5.1f}%)")
    print(f"  Low (<0.6):         {global_confidence['low']:4d} ({global_confidence['low']/total_memories*100:5.1f}%)")


def main():
    ap = argparse.ArgumentParser(description='Check and analyze voting results')
    ap.add_argument('--file', required=False, help='Path to a specific final result JSON file')
    ap.add_argument('--all', action='store_true', help='Analyze all_projects_final.json')
    args = ap.parse_args()
    
    if args.all:
        analyze_all_projects()
    elif args.file:
        filepath = Path(args.file)
        if not filepath.exists():
            print(f"Error: {filepath} not found")
            return
        analyze_voting_result(filepath)
    else:
        files = sorted(FINAL_DIR.glob('*_final.json'))
        if not files:
            print(f"No final result files found in {FINAL_DIR}")
            return
        
        print("Available final result files:")
        for f in files:
            print(f"  - {f.name}")
        print("\nUse --file <filename> to analyze a specific file")
        print("Use --all to analyze all projects together")


if __name__ == '__main__':
    main()
