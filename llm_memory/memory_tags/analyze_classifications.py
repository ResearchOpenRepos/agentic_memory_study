#!/usr/bin/env python3
"""
Analyze classification results and generate statistics.
"""
import json
from pathlib import Path
from collections import defaultdict

OUT_DIR = Path(__file__).parent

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


def analyze_single_project(filepath: Path):
    """Analyze a single project classification file."""
    data = json.loads(filepath.read_text(encoding='utf-8'))
    
    categories = defaultdict(int)
    for label in data['labels']:
        cat = label['category']
        categories[cat] += 1
    
    print(f"\nProject: {data['project']}")
    print(f"Total memories: {data['total_memories']}")
    print(f"Classified: {data['classified_count']}")
    print("\nCategory distribution:")
    
    for cat in sorted(categories.keys()):
        count = categories[cat]
        pct = count / data['total_memories'] * 100
        cat_name = CATEGORY_NAMES.get(cat, f'Unknown ({cat})')
        print(f"  {cat:2d}. {cat_name:35s}: {count:3d} ({pct:5.1f}%)")


def analyze_all_projects(filepath: Path):
    """Analyze all projects from the combined classification file."""
    data = json.loads(filepath.read_text(encoding='utf-8'))
    
    print("=" * 80)
    print("ALL PROJECTS CLASSIFICATION SUMMARY")
    print("=" * 80)
    
    total_memories = 0
    total_classified = 0
    global_categories = defaultdict(int)
    
    for project, proj_data in sorted(data.items()):
        total_memories += proj_data['total_memories']
        total_classified += proj_data['classified_count']
        
        for label in proj_data['labels']:
            cat = label['category']
            global_categories[cat] += 1
    
    print(f"\nTotal projects: {len(data)}")
    print(f"Total memories: {total_memories}")
    print(f"Total classified: {total_classified}")
    
    print("\n" + "=" * 80)
    print("GLOBAL CATEGORY DISTRIBUTION")
    print("=" * 80)
    
    for cat in sorted(global_categories.keys()):
        count = global_categories[cat]
        pct = count / total_memories * 100
        cat_name = CATEGORY_NAMES.get(cat, f'Unknown ({cat})')
        print(f"  {cat:2d}. {cat_name:35s}: {count:4d} ({pct:5.1f}%)")
    
    print("\n" + "=" * 80)
    print("PER-PROJECT BREAKDOWN")
    print("=" * 80)
    
    for project, proj_data in sorted(data.items()):
        categories = defaultdict(int)
        for label in proj_data['labels']:
            cat = label['category']
            categories[cat] += 1
        
        print(f"\n{project} ({proj_data['total_memories']} memories):")
        for cat in sorted(categories.keys()):
            count = categories[cat]
            pct = count / proj_data['total_memories'] * 100
            cat_name = CATEGORY_NAMES.get(cat, f'Unknown ({cat})')
            print(f"  {cat:2d}. {cat_name:35s}: {count:3d} ({pct:5.1f}%)")


def main():
    import argparse
    ap = argparse.ArgumentParser(description='Analyze classification results')
    ap.add_argument('--file', required=False, help='Path to classification JSON file')
    ap.add_argument('--all', action='store_true', help='Analyze all_projects_classifications.json')
    args = ap.parse_args()
    
    if args.all:
        all_file = OUT_DIR / 'all_projects_classifications.json'
        if not all_file.exists():
            print(f"Error: {all_file} not found")
            return
        analyze_all_projects(all_file)
    elif args.file:
        filepath = Path(args.file)
        if not filepath.exists():
            print(f"Error: {filepath} not found")
            return
        analyze_single_project(filepath)
    else:
        # List all classification files
        files = sorted(OUT_DIR.glob('*_classifications.json'))
        if not files:
            print("No classification files found")
            return
        
        print("Available classification files:")
        for f in files:
            print(f"  - {f.name}")
        print("\nUse --file <filename> to analyze a specific file")
        print("Use --all to analyze all projects together")


if __name__ == '__main__':
    main()
