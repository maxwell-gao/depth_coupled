# Compute accounting

The budget limit is 200 GPU-hours. A job charge is its process wall time times the number of reserved GPUs. This includes startup, evaluation, probes, synchronization, checkpoint writes, and idle time inside the job. The job supervisor records this charge. It is not a count of active CUDA kernel time. Idle time between jobs is not charged. The initial CUDA check has a separate conservative allowance.

GPU telemetry samples utilization, memory, and power every five seconds. Short jobs can have few samples. Peak allocated memory from PyTorch excludes CUDA context memory. Report both sources with their scope. The main training log measures peak memory on rank zero; telemetry covers all four GPUs.

## FLOP estimate

All FLOP values are estimates. They are not hardware measurements. Count one multiply-add as two operations. For depth L, width d, context T, and vocabulary V, the main forward matrix cost per token is:

`24 L d^2 + 4 L T d + 2 d V`.

This includes attention projections, both MLP matrices, full attention matrix products, and the output projection. A causal attention kernel can skip part of the attention work. The estimate uses full matrices as a fixed convention. Embedding lookup has no matrix multiplication cost.

`src/depthresearch/costs.py` adds an explicit approximation for normalization, activations, softmax, residual sums, and optimizer arithmetic. Backward work is approximated as twice forward work. AdamW uses 15 scalar operations per parameter update. All DDP ranks perform the optimizer update, so that term includes every rank. Transcendental functions count as one operation in this estimate. Their actual hardware cost differs.

Probe costs include the candidate update, sampled-label Fisher control, weight spectra, internal readouts, every positive and negative perturbation, and matrix products for the Grams. Each symmetric eigensolver is approximated as nine times the cube of its matrix dimension. This term is an order estimate; implementation details affect it.

Memory copies, file I/O, Python work, and communication have wall-time costs. They have no assigned arithmetic FLOP count here. Do not compare this arithmetic estimate with device peak FLOPs as if it were a measured kernel count. Report the measured time beside the estimate. The primary training logs retain their original dense-matrix estimate. The cost report adds the other components from the saved configuration and actual step counts.

The numerical amendment uses fp64 for readouts and finite differences. Nominal arithmetic FLOP counts use the same operation counts for fp32 and fp64; they do not equate hardware throughput. Measured job time captures the precision cost. The original nine primary probes, the numerical diagnosis, and the sixteen-document validation remain in the ledger. The independent JVP diagnosis has measured GPU time but no complete arithmetic FLOP estimate; retain that limitation in the final account.
