#!/usr/bin/env python3
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load_json(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json(data, filepath):
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def main():
    related_memories = load_json(ROOT / 'scripts' / 'related_memories_extracted.json')
    instance_to_project = load_json(ROOT / 'memory' / 'instance_to_project_map.json')
    predecessor_memories = load_json(ROOT / 'scripts' / 'predecessor_memories_by_project_with_iid.json')
    
    result = {}
    
    for instance_id, memories_list in related_memories.items():
        project_name = instance_to_project.get(instance_id)
        
        if not project_name:
            print(f"Warning: No project found for instance_id: {instance_id}")
            result[instance_id] = memories_list
            continue
        
        project_name_key = project_name.replace('/', '__')
        project_memories = predecessor_memories.get(project_name_key, [])
        
        if not project_memories:
            print(f"Warning: No predecessor memories found for project: {project_name}")
            result[instance_id] = memories_list
            continue
        
        last_memories = project_memories[-1].get("memories", [])
        
        memory_id_to_source_iid = {}
        for mem in last_memories:
            memory_id_to_source_iid[mem['memory_id']] = mem.get('source_iid')
        
        updated_memories = []
        for memory in memories_list:
            memory_id = memory['memory_id']
            source_iid = memory_id_to_source_iid.get(memory_id)
            
            updated_memory = {
                'memory_id': memory['memory_id'],
                'title': memory['title'],
                'content': memory['content'],
                'source_iid': source_iid
            }
            updated_memories.append(updated_memory)
            
            if source_iid is None:
                print(f"Warning: No source_iid found for memory_id {memory_id} in project {project_name}")
        
        result[instance_id] = updated_memories
    
    output_path = ROOT / 'scripts' / 'related_memories_with_source_iid.json'
    save_json(result, str(output_path))
    print(f"\nSuccessfully saved result to: {output_path}")
    print(f"Processed {len(result)} instances")

if __name__ == '__main__':
    main()
