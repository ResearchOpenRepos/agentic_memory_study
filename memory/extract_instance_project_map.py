import csv
import json
import sys

csv.field_size_limit(sys.maxsize)

csv_file = 'swebenchpro_metadata.csv'
output_file = 'instance_to_project_map.json'

instance_to_project = {}

with open(csv_file, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    
    for row in reader:
        instance_id = row['instance_id']
        project = row['repo']
        
        instance_to_project[instance_id] = project

with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(instance_to_project, f, indent=2, ensure_ascii=False)

print(f"Processing complete! Processed {len(instance_to_project)} instances")
print(f"Results saved to: {output_file}")

projects = set(instance_to_project.values())
print(f"\nTotal projects: {len(projects)}")

print("\nFirst 5 instances:")
for i, (instance_id, project) in enumerate(list(instance_to_project.items())[:5]):
    print(f"  {instance_id} -> {project}")
