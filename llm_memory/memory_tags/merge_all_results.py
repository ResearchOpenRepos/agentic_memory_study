#!/usr/bin/env python3
"""
Merge all individual project final results into a single all_projects_final.json file.
"""
import json
from pathlib import Path

FINAL_DIR = Path(__file__).parent / 'final_results'

def main():
    all_results = {}
    
    # Find all individual project final files
    project_files = sorted([f for f in FINAL_DIR.glob('*_final.json') if f.name != 'all_projects_final.json'])
    
    print(f"Found {len(project_files)} project files:")
    
    for project_file in project_files:
        try:
            data = json.loads(project_file.read_text(encoding='utf-8'))
            project_name = data.get('project')
            
            if project_name:
                all_results[project_name] = data
                print(f"  ✓ {project_name} ({data.get('total_memories', 0)} memories)")
            else:
                print(f"  ✗ {project_file.name} - missing project name")
        except Exception as e:
            print(f"  ✗ {project_file.name} - error: {e}")
    
    # Save merged results
    output_file = FINAL_DIR / 'all_projects_final.json'
    output_file.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding='utf-8')
    
    print(f"\n{'='*80}")
    print(f"Merged {len(all_results)} projects into {output_file}")
    print(f"{'='*80}")
    
    # Print summary
    total_memories = sum(proj['total_memories'] for proj in all_results.values())
    print(f"\nTotal memories across all projects: {total_memories}")
    
    print("\nProjects included:")
    for project in sorted(all_results.keys()):
        mems = all_results[project]['total_memories']
        runs = all_results[project].get('num_runs', 'N/A')
        print(f"  - {project:40s}: {mems:4d} memories, {runs} runs")

if __name__ == '__main__':
    main()
