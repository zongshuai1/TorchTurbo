# Packed KDA context parallelism on Ascend

For Ling-VL training, the native CP path keeps Q/K/V sharded by token. A rank
communicates only when a sequence crosses the corresponding shard boundary.
The full pack determines which ranks exchange states. The convolution and KDA
operators receive offsets clipped to the local shard, starting at zero.

## Configuration

Merge these settings into the training YAML. The default sequence-parallel
mode remains `ulysses`. All eleven optimization flags default to `false`.
The normal YAML loader now applies `kda_sp_mode` and `kda_cp_backend` to
`EngineConfig`. Check existing files that already specify these keys.

```yaml
engine_config:
  kda_sp_mode: cp
  kda_cp_backend: ascendc
  parallel_plan:
    sp_size: 8
    ep_size: 64
  gbs: 32
  activation_checkpointing:
    enabled: true
    use_reentrant: true
  ops:
    overrides:
      causal_conv1d: ascendc_causal_conv1d
      kda: ascendc_kda

  kda_cp_async: true
  kda_cp_conv_parallel: true
  kda_cp_early_send: true
  kda_cp_cache_offsets: true
  kda_cp_reuse_conv: true
  kda_cp_replay_state: true

  # Enable only after building the optional A3 libraries.
  kda_cp_wave_h: false
  kda_cp_boundary_grad: false
  kda_cp_fast_finalize: false

  # For deterministic, strict Swift packs only.
  kda_cp_pack_ahead: true
  kda_cp_pack_worker: true
```

- **Communication.** Post receives before local preparation. With async CP,
  start the three convolution transfers together and send the outgoing KDA
  state before output finalization. Peer IDs are global ranks, including
  when the SP group starts at a nonzero global rank.
- **Reuse.** Share validated offsets across layers and retain the AscendC
  convolution context for backward. Convolution reuse requires async native
  CP, parallel Q/K/V convolution and the explicit AscendC convolution override.
  Reentrant checkpoints keep one FP32 outgoing state per sending layer
  (2 MiB for 32 heads of 128 by 128). Replay can send it before local
  preparation. The local scan still consumes the real incoming state.
  Replay assumes deterministic checkpoint recomputation with the same layer order.
- **A3 scheduling.** With replay and early send enabled, `wave_h` runs the
  last independent packed segment first on the initial forward pass.
  `boundary_grad` computes the first segment's state gradient and the Q/K/V
  boundary gradients early, so the preceding rank can proceed while other
  segments are still running. A single spanning segment keeps the normal
  dependency. `fast_finalize` writes token-major gradients and returns the
  views expected by autograd.
- **Input.** The ordered reader prefetches up to four batches per rank.
  It requires native AscendC CP, SP size greater than one, a configured
  global batch size, strict Swift PackingDataset and zero caller-configured
  loader workers. With pinned memory, `pack_worker` adds one CPU process per
  rank with a prefetch factor of one. Budget CPU, pinned and shared memory
  accordingly. With `pack_worker` disabled, the ordered reader uses a
  thread. Disable both reader flags to restore the normal loader.

## Optional A3 build

Use a source checkout of TorchTurbo on a Linux A3 training host with CANN
9.2, an initialized Ascend toolkit, PyTorch and torch_npu. Use the training
Python environment and supply the FLA and CATLASS source directories.
The input header set matches flashserve/flash-linear-attention-npu
`d880638c0ec9aa4d14483975f9f036333b3b7dc6` and its CATLASS dependency
`3a6b66970ea1469fb566eb5f50afa9a469606e92`.

```sh
python scripts/npu/kda_cp/build.py /path/to/flash-linear-attention-npu --check
python scripts/npu/kda_cp/build.py /path/to/flash-linear-attention-npu --catlass /path/to/catlass
```

The first command verifies header hashes and applies the changes to temporary
copies without compiling. The second builds the four `libkcp_*.so` files next
to `kda_cp_npu.py`. Use the same build on all ranks. The header changes are
based on [BSD-licensed FLA sources](../../../scripts/npu/kda_cp/FLA-LICENSE.txt).
The builder leaves upstream sources and installed FLA packages unchanged.

Enable the three A3 flags together for the full measured configuration.
The specialized paths target packed BF16 with 32 heads, head dimension 128,
64-token chunks, convolution width 4 and 4,096 tokens per rank. Unsupported
shapes use the regular operator path. Missing libraries on a selected fast
path are an error. Disable all three flags to run without the extra build.

## Measurements on the development training trees

Each row compares two runs on the same four A3 hosts with 16 NPUs per host,
32K sequences, SP 8, EP 64, global batch size 32, BF16 and full reentrant
checkpointing. MoE selective recomputation was disabled. Each 10-step run
uses the mean of steps 4 through 10, including the final step. Hardware
allocations and baselines changed between rounds. Compare within a row only.

| Baseline | Added change | Baseline s/step | Candidate s/step | Time saved |
|---|---|---:|---:|---:|
| Async CP, parallel Q/K/V, early send | Packed offset cache, first pair | 30.444 | 29.757 | 2.25% |
| Cached offsets | Convolution context reuse | 28.935 | 28.122 | 2.81% |
| Both reuse settings | Checkpoint boundary replay | 28.131 | 27.057 | 3.82% |
| Replay | Forward and backward boundary scheduling | 27.862 | 26.142 | 6.17% |
| Boundary scheduling | Fast Finalize, both run orders | 26.627 | 26.169 | 1.72% |
| Fast Finalize | Ordered thread, uninstrumented | 27.048 | 23.710 | 12.34% |
| Ordered thread | One CPU reader process, uninstrumented | 22.985 | 19.767 | 14.00% |

On rank 1, device waits across the state-gradient and three convolution
backward windows fell from 496.095 to 10.618 ms in a profiled step with
boundary scheduling. Moving only the state-gradient send had moved much of
the wait to convolution backward. These overlapping intervals do not measure
end-to-end training time.

The last row measures input handling. Step 10 fell from 28.486 to 21.580 s.
A separate 22-step diagnostic including later garbage collections and the
epoch transition averaged 24.728 versus 21.193 s over steps 4 through 22.
Both runs recorded 64 generation-2 collections across training processes in
steps 4 through 19. Reader processes were excluded. Some stalls moved to
steps 11 and 12, and median input wait at the epoch transition was 5.33 s
with the worker. Automatic garbage collection settings are unchanged.

## Validation limits

In the archived A3 runs, packed two-step forward and backward checks matched
80 of 80 tensors bitwise at each of the seven stages above. A separate input
audit matched 2,560 microbatch digests. Independent end-to-end runs showed
loss and gradient-norm variation. Long-run convergence, random augmentation
and checkpoint resume with the reader were not evaluated. The reader uses
the nonpersistent PyTorch iterator's internal shutdown method on early exit
and errors. Recheck cleanup after upgrading PyTorch.

The archived training tree used Swift 4.4.2 and Transformers 4.57.0 for
the reader comparison. This branch imports APIs from Transformers 5.x.
Follow its [Swift dependencies](../../../scripts/runs/deps/swift_deps.sh)
when testing the integrated model. Local CPU tests exercise the scheduler,
configuration, input ordering, and cleanup without executing the NPU kernels.

These measurements precede integration into this branch. Rebuild the A3
libraries and repeat packed numerical validation before running performance
comparisons on a new build. Keep both sides on identical model, optimizer,
data order and checkpoint settings. Measure both orders and include slow
final steps.
