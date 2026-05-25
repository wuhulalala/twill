# Twill Paper Reproduction

This directory contains a compact reproduction of the scheduling core described
in `twill.pdf`:

- Figure 4: modulo scheduling constraints for a fixed initiation interval.
- Figure 6: warp assignment constraints for variable latency operations,
  register pressure, cross-warp spill latency, and blocking synchronization.
- Algorithm 1: monotone search over initiation interval and schedule length.

It intentionally does not reproduce the paper's CUDA performance experiments,
because those require NVIDIA Hopper/Blackwell hardware and the authors'
lowering pipeline.  The implemented artifact reproduces the paper's central
constraint formulation on small tile-level dependence graphs, including the
simplified Flash Attention example from Figure 1.

## Environment

The local environment is in `.venv` under this working directory.

```bash
uv venv .venv
uv pip install --python .venv/bin/python z3-solver pypdf numpy matplotlib scikit-learn scipy pandas tqdm
```

Run commands with the local interpreter:

```bash
.venv/bin/python twill_repro.py --example flash
```

## Expected Flash Attention Output

The simplified Flash Attention graph has three tile operations:

- `S = gemm(Q, K[i])` on the tensor core.
- `P = exp(S)` on the SFU.
- `O += gemm(P, V[i])` on the tensor core.

The Hopper-like machine model has one TC slot and one SFU slot.  The reproduced
optimal schedule has initiation interval `II = 2`, matching the paper's Figure
1d/1f pipeline: while one iteration performs `P`/`O`, the next iteration issues
the next `S`.

## Other Example

```bash
.venv/bin/python twill_repro.py --example warp-pressure
```

This synthetic graph stresses the warp-specialization constraints by adding
variable latency, blocking edges, and a small per-warp register limit.
