# Aligned profiling layers

User authorized continuous implementation of hierarchical diagnosis and CPU stacks.

- Native CUPTI records clock anchors, external correlation and CUDA-event GPU timestamps in a sidecar.
- Opt-in training semantics records CPU step/phase spans plus paired CUDA event markers. No hotpath device synchronization.
- External nonblocking py-spy samples record realtime brackets and sampling uncertainty; target-scoped ptrace permission only.
- Export joins all clocks before subtracting a shared origin. CPU submission and GPU execution spans remain separate.
- Offline HTML timeline supports selecting a step and drilling into phases, APIs, kernels and CPU stacks. Chrome trace remains exportable.
- Diagnostic summary adds step/phase distributions and robust outlier ranking; local rank evidence is not advertised as distributed ARGUS reproduction.
- Verify synthetic schema/clock/hierarchy cases, real GPU training, sampler permissions, static checks, and report measured overhead separately from the previous CUPTI-only result.

## Implementation evidence

- Real d8 batch8 capture joined all12steps/72phases CPU+GPU,6978kernels and80CPU stacks; no missing GPU markers or native record loss. External sampler retains partial-sample errors explicitly.
- Final collector additionally emits opt-in runtime APIs. Nonlayered mode leaves runtime/CUDA-event collection off.
- Offline canvas viewer supports hierarchy drilldown, matched GPU ranges, stack details and safe SVG density charts; executed JavaScript interaction tests cover controls and PID isolation.
- Three final-build alternating baseline/CUPTI/layered pairs measured0.56% median full-layer slowdown (0.52–0.97%) on real DCLM d8 batch8 seq1024 after warmup; artifact `results/benchmarks/aligned-overhead-final/`.
- Local diagnostics are median/MAD step/phase ranking and bounded log-duration KDE plus temporal Wasserstein comparison. Distributed ARGUS services and native CPU stacks remain outside the implemented local profiling scope.
