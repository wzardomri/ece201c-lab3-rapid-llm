# ECE 201C Project 1 · Attention/FFN disaggregation

Omri Steinberg-Tatman and Alex Zhang

The implementation uses the instructor's [RAPID-LLM course branch](https://github.com/gkarfakis19/Rapid-LLM/tree/ce9bfe7dacbc9cfda8a8338afc9d994b16d40c9c). We run the two prescribed fixed-batch A/F cases first, then use the eight-GPU V10 handout sweep as a system case study.

## Reproduce the runs

From the repository root with Python 3.12:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The raw results are written to `output/lab3/` and presentation figures and tables
are written to `output/lab3/presentation/`. See [README.md](README.md) for the
slide-to-output mapping.

The scripts use the CPU analytical backend. The course A100 hardware YAML is byte-for-byte stock. Its parser interprets the configured 80 GB as 80 GiB and its 1,986 GB/s HBM bandwidth as 1,986 GiB/s. The modeled A/F link uses decimal GB/s, as in the handout's worked transfer example. Project 1 inputs are in `configs/model-config/course_project/qwen3_30b_a3b_inf.yaml` beside the stock Qwen3-30B-A3B dimensions.

## Prescribed two-GPU decode evaluation

At batch 32, a 2,048-token prompt, and 100 GB/s with a 5 µs startup, a one-way A/F message is 128 KiB and takes 6.31072 µs. We price attention and FFN with the instructor's course branch, using `node_breakdown["transformer_time_f"]` as the layer total and `linear_softmax_f` once per decode step. A owns QKV, attention, output projection and the first residual normalization. F owns routing, experts and the second residual normalization. We check the partition against the FFN operations and against the stock decode dispatcher with zero transfer.

| Output | Stock (ms/token) | Serial A/F (ms/token) | Ideal A/F (ms/token) | Max batch on A | Max batch on F |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 152.53 | 153.14 | 142.91 | 386 | 619,050 |
| 256 | 152.64 | 153.25 | 142.91 | 365 | 619,050 |

The capacities are memory-only bounds with each side's static weights and modeled per-request buffers at the final context. A keeps KV, attention weights, embeddings, and the output head. F holds all the expert weights, routes each token to its top eight, and keeps no KV. Its standalone capacity is much higher because this memory estimate counts only its weights and per-step buffers. The feasible decode batch for the pair is limited by A. Stock unchunked B=32 prefill is modeled at 2.52 s and 81.42 GiB, above the configured 80 GiB. The fixed-batch results are analytical **decode** estimates.

## Eight-GPU case study

- **Placement.** Unified uses eight full workers. P/D uses two full prefill workers and six full decode workers. P/A/F uses two full prefill workers and three attention/FFN pairs. Workers replicate the weights for their roles. The FFN GPUs do not exchange expert activations.
- **Memory and prefill.** The Qwen shape has about 61.06 decimal GB of BF16 weights, split into 3.06 GB on A and 58.01 GB on F, and uses 96 KiB of KV per context token. Decode memory includes peak KV, workspace and handoff buffers. The system case study sets aside a 1 GiB reserve and prices prefill in groups of up to four whole requests. It does not interleave prompt segments with decode. The unified layout keeps KV from finished groups resident and tries smaller groups when they allow a larger total batch to fit.
- **Transfers.** Separate prefill sends prompt KV once to decode. Each A/F pair sends one hidden vector per request per direction per layer and decode step. A transfer costs `alpha + bytes / bandwidth`. The ideal case assumes enough independent work and a full-duplex link.
- **Timing.** Per-layer serial time is `tA + tF + 2 * tc`; the ideal steady-state bound is `max(tA, tF, tc)`. Stock RAPID's endpoint integration averages over decode steps. In the two-microbatch sensitivity check, the pair shares the resident memory budget and the modeled step cadence adds two service intervals. First-token time includes prefill of the full batch, the prompt transfer, and the first serial decode step. The model excludes queueing.
- **Throughput.** A unified GPU does prefill and decode in sequence. The split layouts pipeline batches and are limited by the slowest of prefill, prompt transfer and decode. Stock RAPID pads routed work across experts, which can overstate FFN work at small batches. Throughput estimates depend on this timing model, the GPU allocation, and the scheduling assumptions.

## Hardware and launch sensitivities

The hardware sweep re-prices the attention and FFN roles independently using the
course A100 and H100 configurations. The 2× and 4× HBM cases scale only FFN-side
bandwidth in memory. All cases keep the prescribed A/F link and model dimensions.

We also tested a grouped-launch assumption for the two expert GEMMs. Pricing
two groups instead of two launches per expert removes `2 × (128 − 1) × 9 µs`
per MoE layer on A100 in prefill and decode. The approximation holds routing,
GEMM work, memory traffic and capacity fixed. Both the unified and split layouts
receive the same launch assumption, and throughput ratios use their own unified
baseline. The hardware and batch sensitivities build on
[Alex's studies](https://github.com/alexjzhang/Rapid-LLM/commit/ae9809efea19c366fe1c7cf1f0fff085ca0168b7).

## Results files

| File | Contents |
| --- | --- |
| `course_baseline.csv` | Required two-case A/F decode results, one-way transfer costs, stock parity and separate A/F memory limits. |
| `course_sweep.csv` | Sixteen V10 scenarios. Three placements and all A/F timing modes. |
| `matched_batch.csv` | Same scenarios with the same batch per decode lane across all layouts. |
| `fabric_ablation.csv`, `fabric_crossover.csv`, `output_length_ablation.csv` | Link and workload sensitivities. |
| `model_checks.json` | Capacity settings, additional zero-transfer checks and the modeled bandwidth crossover. |
| `hardware_whatif.csv`, `batch_whatif.csv` | Hardware placement, hypothetical FFN HBM and the FFN-to-attention bottleneck transition. |
| `grouped_kernel_check.csv`, `sensitivity_checks.json` | Grouped-launch layout sweeps, checks on launch deductions, batch transition and bandwidth limits. |
| `koyeb_validation.csv`, `megascalelink_validation.csv`, `published_validation.json` | Single-A100 [Llama-3.1-8B serving](https://www.koyeb.com/docs/hardware/gpu-benchmarks#llama-31-8b-instruct) and [MegaScale-Infer link latency](https://arxiv.org/pdf/2504.02263v4#page=14). Koyeb rates use output tokens divided by wall-clock seconds. The link fit uses two endpoints and eleven held-out points. |

The two published datasets check separate parts of the model. The eight-GPU results are simulated. The instructor's [project directions](https://github.com/gkarfakis19/Rapid-LLM/blob/ce9bfe7dacbc9cfda8a8338afc9d994b16d40c9c/PROJECTS.md#project-1-attentionffn-disaggregation-afd) and [course implementation notes](https://github.com/gkarfakis19/Rapid-LLM/blob/ce9bfe7dacbc9cfda8a8338afc9d994b16d40c9c/COURSE_README.md#project-1-attentionffn-disaggregation-qwen3-30b-a3b) describe the prescribed evaluation. Background reading includes [DistServe](https://arxiv.org/abs/2401.09670) and [MegaScale-Infer](https://arxiv.org/abs/2504.02263).
