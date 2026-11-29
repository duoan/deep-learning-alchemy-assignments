# Model-to-kernel attribution implementation plan

> **For agentic workers:** Use executing-plans / bounded parallel implementation, preserving existing workspace changes.

**Goal:** Analyze model modules, ATen operators, shapes, source stacks and GPU kernels from one aligned timeline, with explicit attribution evidence.

**Architecture:** Keep lightweight layered CUPTI mode. Add explicit eager diagnostic operator capture with thread-scoped external correlation IDs, module hooks and tensor metadata; a separate compiled-provenance option retains compiler execution and exports FX/Inductor origins. Decode kernel symbols offline and display exact, compiler-source, and unassigned evidence distinctly.

**Tech Stack:** Python, TorchDispatchMode, installed PyTorch compiler debug artifacts, C++ CUPTI, offline JS canvas/SVG.

**Spec:** User request in session: complete model-layer/operator/kernel/CPU-stack analysis; retain honest attribution under fusion/CUDA graphs.

## Global constraints

- Keep profiling code in profile/, no changes to model math or default compile behavior.
- No per-operator CUDA synchronization or tensor-value reads.
- Deep operator mode explicitly disables torch.compile, announces changed execution mode, and makes no throughput equivalence claim.
- Compiler symbol/source metadata is not automatically a unique runtime operator assignment; unknowns stay unknown.
- Preserve raw symbols and native correlation/graph identities; no retrospective exact attribution without recorded evidence.

## Review focus

- Reused modules, nested hooks, exception cleanup and autograd backward ownership.
- Malformed sidecars and absent ABI/tool/compiler metadata preserve valid native traces with health errors.
- Same-name kernels from different call sites/ranks must not collapse into one alleged model layer.
- Fused compiled operations expose multiple origins and candidates rather than invented one-to-one ownership.
- Counts, CPU durations, GPU interval unions and analytical FLOP/byte estimates have distinct units and scopes.

## Tasks

- [x] Add and test operator/module capture with exact native external IDs and bounded source/tensor metadata.
- [x] Add and test cached symbol decoding and per-event exact correlation joins with coverage and bottleneck tables.
- [x] Add compiled FX/Inductor provenance capture and source matching, preserving ambiguity.
- [x] Add native launch geometry/resources and graph IDs for kernel inspection.
- [x] Integrate explicit CLI modes and real training contexts without affecting default compilation.
- [x] Extend timeline analysis panels, precise dependency drilldown, readable names and uncertainty labels; preserve keyboard controls.
- [x] Verify real compiled/eager training captures, joins and missing-coverage reporting; run static checks/full suite and review.

## Additional evidence and safeguards

- Eager real D8:6734/6734 kernels mapped to ATen;4137 backward calls have creation-module ownership. Retained graphs/hook handles expire at each completed step.
- Compiled real D8:171 direct GEMM kernel links and855 graph-source replay links, with clone-lineage evidence. Compiler source symbols cover5904 additional Triton kernel events. Unknown source/module coverage is explicit.
- Authoritative AOT-scoped mapping resolves114 forward captured extern records across57 Linear sites;228 backward extern records retain unknown ownership when the compiler does not persist their authoritative mapping.
- Native launch geometry, shared memory/registers and graph identifiers are available; no occupancy or actual DRAM-bandwidth inference is claimed.
- Compiled/eager analysis modes are separate and have explicit overhead/compilation behavior. Cache-disabled provenance costs are diagnostic, not throughput benchmarks.
- Large HTML metadata is interned and gzip transported; current browser support is checked. Real Firefox loaded the compiled artifact and selected a step successfully.
- Generated compiler artifacts under results/ are excluded from project Pyright checks; editable source remains checked.

## 2026-11-16 follow-through

User asked to continue until complete. Closed remaining compiled-backward and
fused-launch attribution gaps with exact codegen origins, source invocation/sequence
metadata and runtime fused launch external IDs. Added scoped eager host-phase ATen
capture outside compiled forward/backward. Diagnostic failures preserve model
results/errors and produce explicit health status; metadata counts are checked.
Identity-based restoration and fork guards were added. Previously absent backward
module ownership now has direct compiler evidence; truly shared/fused multi-module
origins remain explicit contributors rather than a fabricated sole owner.

## Final validation

- Final artifact: results/profiling/compiled-d8-analysis/timeline.html.
- Nativecaptureandanalysishealthy;17,531/17,588kernels have recorded sources;
  513/517steady-step kernels assigned, remainingruntimehelpers explicitly unknown.
- Includesflash-attentionforward/backwardgeneratedcalls, codegencreationorigins,
  fusedTritonlaunches, eagerhostphases andlossaccumulation.
- Chromeoperatorreferencecodec preserves all source metadata onCPUevents and
  reconstructs exactinline metadata forHTML;4.04GBrawChrome export reducedto359MB,
  HTML12.1MB. DAGidentitymemoizationavoidsre-expandingsharedsources duringencoding.
- RealFirefox verifiedGPUstep5→BF16GEMM→recordedmodel/operator/source details after
  gziploadingandreferenceexpansion.
