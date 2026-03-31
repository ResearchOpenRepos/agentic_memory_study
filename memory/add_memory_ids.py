#!/usr/bin/env python3
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
GROUPED_INSTANCES_FILE = ROOT / 'scripts' / 'grouped_instances_by_project.json'
INPUT_MEMORY_DIR = ROOT / 'memory' / 'memory_bugfix_0109'
OUTPUT_MEMORY_DIR = ROOT / 'memory' / 'memory_bugfix_0109_with_ids'


def find_memory_file(instance_id):
    for suffix in [1, 2, 3, 4, 5]:
        memory_file = INPUT_MEMORY_DIR / f"{instance_id}_{suffix}_memories.json"
        if memory_file.exists():
            return memory_file, suffix
    return None, None


def process_memories():
    print(f"Loading grouped instances from {GROUPED_INSTANCES_FILE}...")
    with GROUPED_INSTANCES_FILE.open('r', encoding='utf-8') as f:
        grouped_instances = json.load(f)
    
    OUTPUT_MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    
    stats = {
        'total_projects': 0,
        'total_instances': 0,
        'total_memories': 0,
        'missing_files': 0,
        'suffix_distribution': defaultdict(int),
        'by_project': defaultdict(lambda: {
            'instances': 0,
            'memories': 0,
            'max_memory_id': 0,
            'missing_files': 0
        })
    }
    
    for project, instances in grouped_instances.items():
        print(f"\nProcessing project: {project}")
        stats['total_projects'] += 1
        
        memory_id_counter = 1
        
        for instance_data in instances:
            instance_id = instance_data[0]
            
            memory_file, suffix = find_memory_file(instance_id)
            
            if memory_file is None:
                print(f"  Warning: No memory file found for {instance_id}")
                stats['missing_files'] += 1
                stats['by_project'][project]['missing_files'] += 1
                continue
            
            stats['suffix_distribution'][suffix] += 1
            
            with memory_file.open('r', encoding='utf-8') as f:
                memories = json.load(f)
            
            memories_with_ids = []
            for memory in memories:
                memory_with_id = {
                    'memory_id': memory_id_counter,
                    'title': memory['title'],
                    'content': memory['content']
                }
                memories_with_ids.append(memory_with_id)
                memory_id_counter += 1
            
            output_file = OUTPUT_MEMORY_DIR / f"{instance_id}_{suffix}_memories.json"
            with output_file.open('w', encoding='utf-8') as f:
                json.dump(memories_with_ids, f, indent=2, ensure_ascii=False)
            
            stats['total_instances'] += 1
            stats['total_memories'] += len(memories_with_ids)
            stats['by_project'][project]['instances'] += 1
            stats['by_project'][project]['memories'] += len(memories_with_ids)
        
        stats['by_project'][project]['max_memory_id'] = memory_id_counter - 1
        print(f"  Processed {stats['by_project'][project]['instances']} instances")
        print(f"  Total memories: {stats['by_project'][project]['memories']}")
        print(f"  Max memory_id: {stats['by_project'][project]['max_memory_id']}")
        if stats['by_project'][project]['missing_files'] > 0:
            print(f"  Missing files: {stats['by_project'][project]['missing_files']}")
    
    return stats


def save_stats(stats):
    stats_file = OUTPUT_MEMORY_DIR / 'memory_id_assignment_stats.txt'
    
    with stats_file.open('w', encoding='utf-8') as f:
        f.write("Memory ID Assignment Statistics\n")
        f.write("=" * 100 + "\n\n")
        
        f.write("Overall Statistics:\n")
        f.write("-" * 100 + "\n")
        f.write(f"Total projects:   {stats['total_projects']}\n")
        f.write(f"Total instances:  {stats['total_instances']}\n")
        f.write(f"Total memories:   {stats['total_memories']}\n")
        f.write(f"Missing files:    {stats['missing_files']}\n")
        
        f.write("\nFile Suffix Distribution:\n")
        f.write("-" * 100 + "\n")
        for suffix in sorted(stats['suffix_distribution'].keys()):
            count = stats['suffix_distribution'][suffix]
            f.write(f"  __{suffix}_memories.json: {count} files\n")
        
        f.write("\n" + "=" * 100 + "\n")
        f.write("Statistics by Project:\n")
        f.write("=" * 100 + "\n\n")
        
        for project in sorted(stats['by_project'].keys()):
            proj_stats = stats['by_project'][project]
            f.write(f"Project: {project}\n")
            f.write("-" * 100 + "\n")
            f.write(f"  Instances:      {proj_stats['instances']}\n")
            f.write(f"  Memories:       {proj_stats['memories']}\n")
            f.write(f"  Max memory_id:  {proj_stats['max_memory_id']}\n")
            if proj_stats['missing_files'] > 0:
                f.write(f"  Missing files:  {proj_stats['missing_files']}\n")
            f.write("\n")
        
        f.write("=" * 100 + "\n")
    
    print(f"\nSaved statistics to {stats_file}")


def print_summary(stats):
    print("\n" + "=" * 100)
    print("Memory ID Assignment Summary")
    print("=" * 100)
    print(f"Total projects:   {stats['total_projects']}")
    print(f"Total instances:  {stats['total_instances']}")
    print(f"Total memories:   {stats['total_memories']}")
    print(f"Missing files:    {stats['missing_files']}")
    
    print("\nFile Suffix Distribution:")
    for suffix in sorted(stats['suffix_distribution'].keys()):
        count = stats['suffix_distribution'][suffix]
        print(f"  __{suffix}_memories.json: {count} files")
    
    print("=" * 100)


def main():
    print("=" * 100)
    print("Adding Memory IDs to Memory Files")
    print("=" * 100)
    
    stats = process_memories()
    
    print_summary(stats)
    
    save_stats(stats)
    
    print(f"\nOutput directory: {OUTPUT_MEMORY_DIR}")
    print("\nProcessing complete!")


if __name__ == '__main__':
    main()
