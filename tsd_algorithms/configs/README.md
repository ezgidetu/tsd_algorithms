# Config files

Every config here has two parts. A small set of fields the shared framework
(`TSDAlgorithm`/`MultiGPUMixin` and the `mirt()`/`tddip()`/`dds()`/`dds_video()`
entry points) understands on its own, listed below, and whatever else the
specific algorithm needs (model architecture, learning rates, diffusion
schedule, ...), which is entirely up to that algorithm and not enumerated
here.

None of the framework fields are required in a config file. Each has a
default, read via `getattr(config, name, default)`, so a config that omits
one is relying on that default, not missing something broken. List a field
explicitly only when you want a non-default value.

## Framework fields

| Field | Default | Meaning |
|---|---|---|
| `seed` | none, read directly | every entry point calls `torch.manual_seed(config.seed)` before building the solver |
| `device` | `y`'s own device if CUDA, else CUDA if available, else CPU | filled in automatically by the entry point if absent; rarely needs to be set in the file |
| `istest` | `false` | `false` runs `solver.run(...)`, `true` runs `solver.evaluate(...)` instead |
| `active_set_size` | the full sequence length `T` | size of the active set `B` drawn each step |
| `frame_sampling` | `random` | how the active set is drawn when every map is framewise: `random` (with replacement), `shuffled` (a permutation drained without replacement), or `ordered` (sequential sweep). Ignored when any map is windowed or global, those force an ordered sweep or the full set regardless. |
| `temporal_radius` | `1` | halo width for a windowed map; only matters once a neighbor-coupled regularizer is attached, and is auto-widened to match a regularizer's own `required_temporal_radius` if that is larger |
| `temporal_chunk_size` | `2` | frames processed per chunk for a windowed map |
| `partition_size` | none (no partitioning) | splits the sequence into contiguous partitions solved one after the other, for a method whose maps cannot be chunked, such as a global Ψ that takes only a limited number of frames. Only valid for a method with no trainable time-invariant parameter |
| `save_period` | `20` | steps between `log_status` prints |
| `gpu_num` | `0` | only read by `dds()`/`dds_video()` to build a `"cuda:{gpu_num}"` device string when `device` is not already set; `mirt()`/`tddip()` do not use it |

## Algorithm-specific fields

Everything else belongs to the specific algorithm and is organized however
that algorithm's `__init__` expects. SAMCIRT and TD-DIP keep their fields
flat at the top level (`lr_inv`, `latent_dim`, ...); the DDS family groups
its model, diffusion, and sampling parameters into `model:`, `diffusion:`,
and `sampling:` sub-sections, since that structure carries over more
directly from the DDS reference implementation.
