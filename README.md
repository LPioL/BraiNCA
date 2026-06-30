# BraiNCA 3x3 Long-Range Morphogenesis

Minimal code for the 3x3 morphogenesis experiment with long-range connections.

## Files

- `code_morphogenesis/morphogenesis_common.py`: shared target generation, attention aggregation, training loop, metrics, and evaluation helpers.
- `code_morphogenesis/brainca_3x3_longrange.py`: 3x3 BraiNCA model with scale-free long-range connections.
- `code_morphogenesis/run_parallel_3x3_longrange.py`: parallel launcher for independent morphogenesis runs.

Example:

```bash
python code_morphogenesis/run_parallel_3x3_longrange.py \
  --hidden_channels 9 \
  --total_simulations 100 \
  --seed_start 42 \
  --grid_size 16 \
  --num_episodes 5000 \
  --num_steps 35
```
