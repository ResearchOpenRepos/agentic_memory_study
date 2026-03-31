#!/usr/bin/env python3
import json
import sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[3]
EMBEDDING_RECALL_DIR = ROOT / 'embeddings' / 'recall_result'
PREDECESSOR_MEMORIES_FILE = ROOT / 'scripts' / 'predecessor_memories_by_project_with_iid.json'
GROUPED_INSTANCES_FILE = ROOT / 'scripts' / 'grouped_instances_by_project.json'
RELATED_MEMORIES_FILE = ROOT / 'scripts' / 'related_memories_extracted.json'
CASE_SIMILARITY_DIR = ROOT / 'embeddings' / 'case_similarity'
OUTPUT_DIR = Path(__file__).resolve().parent


def load_json(file_path):
    with file_path.open('r', encoding='utf-8') as f:
        return json.load(f)


def build_memory_source_map(predecessor_memories):
    memory_source_map = {}
    for project, cases in predecessor_memories.items():
        for case in cases:
            instance_id = case['instance_id']
            for mem in case['memories']:
                memory_id = mem['memory_id']
                source_iid = mem['source_iid']
                memory_source_map[(instance_id, memory_id)] = source_iid
    return memory_source_map


def build_relevant_memories_map(related_memories):
    relevant_map = {}
    for instance_id, memories in related_memories.items():
        relevant_map[instance_id] = [mem['memory_id'] for mem in memories]
    return relevant_map


def get_project_from_instance_id(instance_id):
    if instance_id.startswith('instance_'):
        rest = instance_id[len('instance_'):]
        parts = rest.split('-')
        if parts:
            return parts[0]
    return None


def load_case_similarities(project):
    project_filename = project.replace('__', '_')
    similarity_file = CASE_SIMILARITY_DIR / f'{project_filename}_similarities.json'
    if not similarity_file.exists():
        return {}
    
    data = load_json(similarity_file)
    
    similarity_map = {}
    for sim_entry in data.get('similarities', []):
        inst1 = sim_entry['instance_1']
        inst2 = sim_entry['instance_2']
        sim_value = sim_entry['similarity']
        
        similarity_map[(inst1, inst2)] = sim_value
        similarity_map[(inst2, inst1)] = sim_value
    
    return similarity_map


def normalize_scores(scores):
    if not scores:
        return scores
    min_score = min(scores)
    max_score = max(scores)
    if max_score == min_score:
        return [0.0] * len(scores)
    return [(s - min_score) / (max_score - min_score) for s in scores]


def hybrid_rerank_with_ps_similarity(instance_id, embedding_results, memory_source_map, 
                                      similarity_map, beta=0.0):
    reranked = []
    embedding_scores = []
    ps_similarities = []
    
    for memory_id, title, embedding_score in embedding_results:
        source_iid = memory_source_map.get((instance_id, memory_id))
        
        if source_iid is None or (instance_id, source_iid) not in similarity_map:
            ps_similarity = 0.0
        else:
            ps_similarity = similarity_map[(instance_id, source_iid)]
        
        embedding_scores.append(embedding_score)
        ps_similarities.append(ps_similarity)
        
        reranked.append({
            'memory_id': memory_id,
            'title': title,
            'embedding_score': embedding_score,
            'ps_similarity': ps_similarity
        })
    
    normalized_embedding = normalize_scores(embedding_scores)
    normalized_ps_sim = normalize_scores(ps_similarities)
    
    for i, item in enumerate(reranked):
        item['normalized_embedding'] = normalized_embedding[i]
        item['normalized_ps_similarity'] = normalized_ps_sim[i]
        item['final_score'] = normalized_embedding[i] + beta * normalized_ps_sim[i]
    
    reranked.sort(key=lambda x: -x['final_score'])
    
    return reranked


def process_all_instances(beta=0.0):
    print("=" * 100)
    print(f"Hybrid Reranking: EMBEDDING + Problem Statement Similarity (beta={beta})")
    print("=" * 100)
    
    print("\nLoading data...")
    grouped_instances = load_json(GROUPED_INSTANCES_FILE)
    predecessor_memories = load_json(PREDECESSOR_MEMORIES_FILE)
    related_memories = load_json(RELATED_MEMORIES_FILE)
    
    print("Building maps...")
    memory_source_map = build_memory_source_map(predecessor_memories)
    relevant_memories_map = build_relevant_memories_map(related_memories)
    
    print(f"Found {len(memory_source_map)} memory-source mappings")
    print(f"Found {len(relevant_memories_map)} instances with relevant memories")
    
    similarity_cache = {}
    
    result_by_project = defaultdict(list)
    stats = {
        'total_instances': 0,
        'instances_with_memories': 0,
        'total_memories_processed': 0,
        'projects_processed': set()
    }
    
    print("\nProcessing embedding recall results...")
    recall_files = sorted(EMBEDDING_RECALL_DIR.glob('instance_*.json'))
    
    for recall_file in recall_files:
        instance_id = recall_file.stem
        
        embedding_results = load_json(recall_file)
        
        if not embedding_results:
            continue
        
        stats['total_instances'] += 1
        stats['instances_with_memories'] += 1
        stats['total_memories_processed'] += len(embedding_results)
        
        project_name = get_project_from_instance_id(instance_id)
        
        if project_name:
            stats['projects_processed'].add(project_name)
            
            if project_name not in similarity_cache:
                print(f"  Loading case similarities for project: {project_name}")
                similarity_cache[project_name] = load_case_similarities(project_name)
            
            similarity_map = similarity_cache[project_name]
            
            rankings = hybrid_rerank_with_ps_similarity(
                instance_id, 
                embedding_results, 
                memory_source_map,
                similarity_map,
                beta=beta
            )
            
            relevant_memories = relevant_memories_map.get(instance_id, [])
            
            result_by_project[project_name].append({
                'instance_id': instance_id,
                'rankings': [item['memory_id'] for item in rankings],
                'relevant_memories': relevant_memories
            })
        
        if stats['total_instances'] % 100 == 0:
            print(f"  Processed {stats['total_instances']} instances...")
    
    print(f"\nProcessed {stats['total_instances']} instances")
    print(f"Instances with memories: {stats['instances_with_memories']}")
    print(f"Total memories processed: {stats['total_memories_processed']}")
    print(f"Projects processed: {len(stats['projects_processed'])}")
    
    beta_dir = OUTPUT_DIR / f'beta_{beta}'
    beta_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = beta_dir / f'ps_similarity_hybrid_beta{beta}.json'
    with output_file.open('w', encoding='utf-8') as f:
        json.dump(dict(result_by_project), f, indent=2, ensure_ascii=False)
    
    print(f"\nSaved results to {output_file}")
    
    stats_file = beta_dir / f'ps_similarity_hybrid_beta{beta}_stats.txt'
    with stats_file.open('w', encoding='utf-8') as f:
        f.write(f"Problem Statement Similarity Hybrid Statistics (beta={beta})\n")
        f.write("=" * 100 + "\n\n")
        f.write(f"Total instances: {stats['total_instances']}\n")
        f.write(f"Instances with memories: {stats['instances_with_memories']}\n")
        f.write(f"Total memories processed: {stats['total_memories_processed']}\n")
        f.write(f"Projects processed: {len(stats['projects_processed'])}\n")
        f.write(f"\nParameters:\n")
        f.write(f"  beta (PS similarity weight): {beta}\n")
        f.write(f"  Formula: final_score = embedding_score + beta * normalized(ps_similarity)\n")
        f.write(f"\nOutput structure:\n")
        f.write(f"  - Organized by project\n")
        f.write(f"  - Each instance contains:\n")
        f.write(f"    * instance_id\n")
        f.write(f"    * rankings (list of memory_ids sorted by final_score)\n")
        f.write(f"    * relevant_memories (memory_ids used by this instance)\n")
    
    print(f"Saved statistics to {stats_file}")
    
    return output_file


if __name__ == '__main__':
    beta = 0.0
    
    if len(sys.argv) > 1:
        beta = float(sys.argv[1])
    
    output_file = process_all_instances(beta=beta)
    
    print("\n" + "=" * 100)
    print("Problem statement similarity hybrid reranking complete!")
    print("=" * 100)
