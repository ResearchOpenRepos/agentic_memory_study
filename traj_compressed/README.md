# Trajectory Compression

LLM-based compression of agent execution trajectories for memory annotation.

## Structure

```
traj_compressed/
├── compressed_trajs/         # Compressed outputs
├── compress_trajs.py         # Main compression script
├── check_compressed.py       # Validation
└── config.json               # Configuration
```

## Scripts

### compress_trajs.py
Compresses long trajectories (hundreds of steps) into concise summaries.

**Usage**:
```bash
# Single trajectory
python compress_trajs.py --instance_id <instance_id>

# All trajectories with parallel shards
python compress_trajs.py --process_all --shards 5
```

**Output**: `compressed_trajs/<instance_id>_compressed.json`
