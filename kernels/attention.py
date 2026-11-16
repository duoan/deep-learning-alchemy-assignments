"""Placeholder for a custom RTX attention kernel; no implementation yet.

Initial target: RTX 5070 Ti (SM120), BF16 causal self-attention, head dimension
64, sequence length 1024, dropout 0, with forward and backward support.

The production model continues using PyTorch scaled_dot_product_attention.
Before integration, compare outputs and Q/K/V gradients against an independent
reference, then benchmark against the existing SDPA backend on the target GPU.
"""
