# What the M1 measurements show

The strongest result is **smaller retained label data on connected sandstone**. It does not translate into a tenfold runtime or process-memory improvement.

## Storage between passes

| Volume | Selective bytes | All runs, same codec | Dense labels, LZ4 | Dense ÷ selective |
|---|---:|---:|---:|---:|
| [Fontainebleau](font.csv) | 76,796 | 1,054,223 | 3,623,047 | 47.2× |
| [Berea crop](berea.csv) | 436,467 | 3,272,086 | 10,697,723 | 24.5× |
| [Fragmented control](fragmented.csv) | 558,451 | 597,014 | 787,170 | 1.41× |

`retained_run_bytes` sums the encoded interiors retained across slabs. It excludes the original file, face arrays, component equivalences, per-slab bookkeeping, worker buffers and output. All three strategies use the same stitching logic. The run methods reread input during reconstruction. Dense compressed labels do not. The same-codec control isolates the benefit of omitting one region from each slab.

A separate full Berea check used all 536,756,224 voxels. The Blood pipeline and dense compressed pipeline produced identical files by direct comparison, with 110,333,645 spanning voxels. Their retained payloads were 3,124,882 and 87,971,525 bytes. The output SHA-256 was `9e351e8e716e7263ea531b5bdc56af8abe59298c0540796a59dd225841c0b12a`. This single correctness check is outside the timing study.

## Runtime and memory

Milliseconds, median of five trials. Both slab methods used four CPU workers. Brackets give minimum and maximum. Whole-volume reference uses cc3d. Metal uses one host process and GPU threads.

| Volume | Selective | Dense LZ4 | Reference | Metal |
|---|---:|---:|---:|---:|
| Fontainebleau | 71 [58, 87] | 99 [78, 161] | 166 [115, 209] | 162 [143, 240] |
| Berea crop | 281 [274, 307] | 279 [269, 296] | 370 [312, 409] | 228 [200, 357] |
| Fragmented | 23 [22, 26] | 14 [14, 15] | 12 [11, 12] | 69 [65, 86] |

`seconds` includes raw reads, worker launch, merging, reconstruction and writing the classified volume. It excludes Python startup, dataset preparation, the JSON report and checksum verification. Metal includes shader setup. `wall_seconds` includes subprocess startup and monitoring. For example, median wall times were 157 ms for selective and 213 ms for dense LZ4 on Fontainebleau. Timing ranges overlap for several comparisons. The fragmented control favors whole-volume labeling.

Median sampled peak process memory for selective versus dense was 50.7 versus 115.4 MiB on Fontainebleau and 218.6 versus 545.8 MiB on the Berea crop. The monitor sums resident memory across the child tree every 10 ms. It can miss brief peaks, count shared pages twice and omit private GPU allocations. Do not compare GPU memory using these figures.

## Parallel scaling

- **Strong scaling.** For fixed Fontainebleau input, selective took 162, 92 and 71 ms at 1, 2 and 4 workers. Four workers achieved 2.27× speedup and about 57% parallel efficiency.
- **Weak scaling.** Each worker received one identical 32 × 724 × 724 Berea slab. Medians were [107 ms](weak1.csv), [168 ms](weak2.csv) and [281 ms](weak4.csv) at 1, 2 and 4 workers. The additional interfaces, input traffic and serial stages matter. This experiment does not isolate their individual costs.

## Protocol and limits

Run `make reproduce` on Apple Silicon. The recorded run used macOS 27.2.1, an M1 with 8 GiB, Blood 0.0.23 in release mode, Python 3.12 and the dependencies in `uv.lock`. Each benchmark runs five shuffled rounds with seed 0. Each CSV records configurations, timings, counts, sampled RSS in MiB, and a digest of the complete output. All 165 rows matched the corresponding reference. Small tests also use a separate two-ended flood fill.

The inputs were the entire 300 × 288 × 288 Fontainebleau volume, Berea slices 448 through 575, and an independent synthetic 96³ Bernoulli mask with probability 0.315 and NumPy seed 449. Slabs were 32 slices deep. The real samples informed algorithm design, so these are exploratory results. A stronger publication study needs held-out rock types, a second machine, and direct comparisons against Crackle and tilewise recomputation. A useful next experiment is switching representations using a sample of run density before materializing large run tables.
