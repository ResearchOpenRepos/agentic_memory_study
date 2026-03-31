#!/usr/bin/env python3
"""
Script to organize memory files by project.
Reads memory files from memory_bugfix_0109_with_ids directory,
groups them by project, and outputs a JSON file with memories sorted by memory_id.
"""

import json
import os
from pathlib import Path
from collections import defaultdict

def extract_iid_from_filename(filename):
    """
    Extract the instance ID (iid) from a memory filename.
    Removes the _1_memories.json or _2_memories.json suffix.
    
    Args:
        filename: The memory filename (e.g., "instance_..._1_memories.json")
    
    Returns:
        The instance ID without the suffix
    """
    if filename.endswith('_1_memories.json'):
        return filename[:-len('_1_memories.json')]
    elif filename.endswith('_2_memories.json'):
        return filename[:-len('_2_memories.json')]
    else:
        return filename

def main():
    # Define paths
    script_dir = Path(__file__).parent
    memory_dir = script_dir / 'memory_bugfix_0109_with_ids'
    mapping_file = script_dir / 'instance_to_project_map.json'
    output_file = script_dir / 'memories_by_project.json'
    
    # Load the instance to project mapping
    print(f"Loading instance to project mapping from {mapping_file}...")
    with open(mapping_file, 'r') as f:
        instance_to_project = json.load(f)
    
    # Dictionary to store memories by project
    project_memories = defaultdict(list)
    
    # Process each memory file
    print(f"Processing memory files from {memory_dir}...")
    memory_files = sorted(memory_dir.glob('*.json'))
    print(f"Found {len(memory_files)} memory files")
    
    processed_count = 0
    skipped_count = 0
    
    for memory_file in memory_files:
        filename = memory_file.name
        
        # Extract the iid from the filename
        iid = extract_iid_from_filename(filename)
        
        # Look up the project for this iid
        if iid not in instance_to_project:
            print(f"Warning: No project mapping found for {iid}")
            skipped_count += 1
            continue
        
        project = instance_to_project[iid]
        
        # Load the memories from the file
        try:
            with open(memory_file, 'r') as f:
                memories = json.load(f)
            
            # Add all memories to the project's list
            project_memories[project].extend(memories)
            processed_count += 1
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            skipped_count += 1
    
    print(f"\nProcessed {processed_count} files successfully")
    print(f"Skipped {skipped_count} files")
    
    # Sort memories within each project by memory_id
    print("\nSorting memories by memory_id for each project...")
    for project in project_memories:
        project_memories[project].sort(key=lambda m: m.get('memory_id', 0))
    
    # Convert defaultdict to regular dict for JSON serialization
    result = dict(project_memories)
    
    # Check if memory_ids are strictly increasing from 1
    print("\nChecking memory_id sequences...")
    all_valid = True
    for project, memories in sorted(result.items()):
        if not memories:
            print(f"  {project}: No memories (EMPTY)")
            continue
        
        memory_ids = [m.get('memory_id', None) for m in memories]
        expected_ids = list(range(1, len(memories) + 1))
        
        if memory_ids == expected_ids:
            print(f"  {project}: ✓ Valid (1 to {len(memories)})")
        else:
            all_valid = False
            first_id = memory_ids[0] if memory_ids else None
            last_id = memory_ids[-1] if memory_ids else None
            
            # Find gaps or duplicates
            issues = []
            if first_id != 1:
                issues.append(f"starts at {first_id}")
            
            # Check for gaps or duplicates
            for i in range(len(memory_ids) - 1):
                if memory_ids[i] is None or memory_ids[i+1] is None:
                    issues.append("contains None")
                    break
                diff = memory_ids[i+1] - memory_ids[i]
                if diff != 1:
                    if diff == 0:
                        issues.append(f"duplicate at {memory_ids[i]}")
                    elif diff < 0:
                        issues.append(f"decreases at {memory_ids[i]}")
                    else:
                        issues.append(f"gap from {memory_ids[i]} to {memory_ids[i+1]}")
                    break
            
            print(f"  {project}: ✗ Invalid - {', '.join(issues)} (range: {first_id} to {last_id}, count: {len(memories)})")
    
    if all_valid:
        print("\n✓ All projects have valid memory_id sequences!")
    else:
        print("\n✗ Some projects have invalid memory_id sequences!")
    
    # Print statistics
    print("\nProject statistics:")
    for project, memories in sorted(result.items()):
        print(f"  {project}: {len(memories)} memories")
    
    # Save the result
    print(f"\nSaving results to {output_file}...")
    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(f"Done! Results saved to {output_file}")

if __name__ == '__main__':
    main()
