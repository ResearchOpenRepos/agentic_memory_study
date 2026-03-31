# LLM

LLM API client. All LLM requests are initiated through this client.

## Components

- `llm_client.py`: Unified interface for OpenAI API calls

## Used By

- `traj_compressed/compress_trajs.py` (trajectory compression)
- `llm_memory/label_related_memory.py` (relevance annotation)
- `llm_memory/memory_tags/classify_with_voting.py` (category classification)
