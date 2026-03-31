import csv
import json
import re
import sys

csv.field_size_limit(sys.maxsize)

csv_file = 'swebenchpro_metadata.csv'
output_file = 'modified_files_by_instance.json'

def extract_modified_files_from_patch(patch_content):
    modified_files = []
    
    if not patch_content:
        return modified_files
    
    lines = patch_content.split('\n')
    
    for i, line in enumerate(lines):
        if line.startswith('diff --git'):
            match = re.match(r'diff --git a/(.*?) b/(.*)', line)
            if match:
                old_path = match.group(1)
                new_path = match.group(2)
                
                is_new_file = False
                if i + 1 < len(lines):
                    next_line = lines[i + 1]
                    if next_line.startswith('new file mode'):
                        is_new_file = True
                
                if not is_new_file and old_path not in modified_files:
                    modified_files.append(old_path)
    
    return modified_files

result = {}

with open(csv_file, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    
    for row in reader:
        instance_id = row['instance_id']
        patch = row['patch']
        
        modified_files = extract_modified_files_from_patch(patch)
        result[instance_id] = modified_files

with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(result, f, indent=2, ensure_ascii=False)

print(f"Processing complete! Processed {len(result)} instances")
print(f"Results saved to: {output_file}")

print("\nFirst 3 instances:")
for i, (instance_id, files) in enumerate(list(result.items())[:3]):
    print(f"\n{instance_id}:")
    print(f"  Modified files: {len(files)}")
    if files:
        print(f"  File list: {files[:3]}{'...' if len(files) > 3 else ''}")
