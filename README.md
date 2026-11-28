# ECE 201C Lab 3 · Attention/FFN disaggregation

Omri Steinberg-Tatman and Alex Zhang

We use RAPID-LLM to estimate the cost of placing attention and feed-forward (FFN) on
separate GPUs during decode. We run the two prescribed A100/Qwen3 cases, then compare
three eight-GPU layouts and vary link speed, output length, hardware placement, batch
size, and the cost of expert launches.

The report uses this fork’s [`course` branch](https://github.com/wzardomri/ece201c-lab3-rapid-llm/tree/course),
based on the instructor’s [course commit `ce9bfe7`](https://github.com/gkarfakis19/Rapid-LLM/tree/ce9bfe7dacbc9cfda8a8338afc9d994b16d40c9c).
The prescribed cases use 2,048 prompt tokens and batch 32, with 128 or 256 output
tokens, a 100 GB/s link, and 5 µs startup.

## Results

| Experiment | Result |
| --- | --- |
| Fixed batch of 32 | The split takes 153.14 and 153.25 ms per token in serial for 128 and 256 output tokens. The ideal overlap bound is 142.91 ms per token in both cases. |
| Eight-GPU sweep | Unified leads all 16 cases under both launch assumptions. In stock RAPID, at a 32K prompt and 128 outputs, the three-way split raises decode capacity from 262 to 390 tokens/s versus P/D. Prefill caps both at 40 tokens/s end to end. |
| Bandwidth | Stock RAPID crosses near 7.42 GB/s for a 1K prompt, 512 outputs and 20 µs startup. With grouped launches, serial P/A/F stays below its unified baseline over the tested 0.5–400 GB/s range. |
| Long responses | At a 32K prompt, 2,048 outputs, 400 GB/s and 1 µs, serial P/A/F reaches 1.90× stock unified. The grouped case reaches 1.17× grouped unified and ties grouped P/D. |
| GPU placement | At batch 32 and 128 outputs, the ideal split estimate is 142.91 ms/token on two A100s, 142.79 with H100 for attention, and 131.81 with H100 for FFN. Grouped launches on two A100s lower it to 33.18. |

![Simulated throughput relative to unified serving within each launch model, by output length at a 32K prompt and 400 GB/s link](docs/throughput-by-output.png)

Every curve is normalized to unified serving under the same launch assumption.
The grouped-launch estimate removes 254 excess expert GEMM launches per MoE layer in
prefill and decode (2.286 ms per layer on A100). It keeps the GEMM work and memory
traffic fixed, including RAPID's routing padding. All results are analytical simulation
estimates. The sensitivity studies build on [Alex's hardware and grouped-launch analysis](https://github.com/alexjzhang/Rapid-LLM/commit/ae9809efea19c366fe1c7cf1f0fff085ca0168b7).

At the fixed 2K prompt and 256 outputs, the grouped batch sweep brackets the switch
from FFN-limited to attention-limited at batch 179 on the A100 pair and 160 on the
H100 pair. The sweep and the HBM scaling cases are in
[`results/batch_whatif.csv`](results/batch_whatif.csv) and
[`results/hardware_whatif.csv`](results/hardware_whatif.csv).

## Reproduce the presentation

Clone the repository and run with Python 3.12:

```sh
git clone --branch course --single-branch https://github.com/wzardomri/ece201c-lab3-rapid-llm.git
cd ece201c-lab3-rapid-llm
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The simulator runs on CPU. Its A100 and Qwen3 configurations are included, along with
the numerical inputs for the published benchmark checks. The run uses the course
analytical backend and requires no model weights, datasets, or GPU. The stock and sensitivity simulations share timing caches. The script prints each
stage as it starts. Use
`python reproduce.py --output /path/to/results` to choose another output directory.

If you already cloned this fork, switch to `course` and run `git pull --ff-only`
to pick up the latest revision.

The default output directory, `output/lab3/`, contains the raw results. The
tables, plots and numeric slide claims are in `output/lab3/presentation/`. Each table is
exported as CSV and Markdown. The plots are exported as PNG and SVG.
`slide_claims.json` gathers the reported numbers and `render_manifest.json` records
the hashes of the inputs and generated presentation files.

| Slide | Regenerated data |
| --- | --- |
| 3 · Worker placement | `presentation/slide03_placement.csv` |
| 4 · Timing and memory | `presentation/slide_claims.json` gives the memory-fit example. See `model_checks.json` and `course_sweep.csv` for its inputs. |
| 5 · Prompt and decode transfers | `presentation/slide05_transfers.csv` and `presentation/slide_claims.json` |
| 6 · Published timing checks | `presentation/slide06_link_validation.csv`, `koyeb_validation.csv` and `published_validation.json` |
| 7 · Fixed-batch evaluation | `presentation/slide07_course_baseline.csv`, `course_baseline.csv`, `hardware_whatif.csv` and `batch_whatif.csv` |
| 8 · Eight-GPU comparison | `presentation/slide08_system_sweep.csv`, `course_sweep.csv`, `matched_batch.csv` and `grouped_kernel_check.csv` |
| 9 · Bandwidth crossover | `presentation/fabric.png`, `fabric_crossover.csv`, `fabric_ablation.csv`, `grouped_kernel_check.csv` and `sensitivity_checks.json` |
| 10 · Output length | `presentation/length.png`, `output_length_ablation.csv` and `grouped_kernel_check.csv` |

The checked-in `results/` directory contains the raw results used in the report.
See [the project notes](PROJECT1.md) for timing and memory assumptions, the prescribed
configurations, and the source for each benchmark. The course starter documentation
follows below.

<details>
<summary>Upstream RAPID-LLM reference</summary>

## RAPID-LLM (course branch)

RAPID-LLM estimates how long a large language model takes to run on given hardware, and how much
GPU memory it needs. It does not run the model. It turns the model shape (layers, hidden size,
heads, experts) into matrix multiplications and other operations, prices each one from the GPU's
compute rate and memory bandwidth, adds communication time when several GPUs work together, and
adds everything up.

This course branch runs on the analytical backend. This file covers setup, running a config and
how RAPID-LLM prices a decode step. For the course projects, read
[COURSE_README.md](COURSE_README.md): the helpers we added and where to start in the code.

## Setup (Python 3.12)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
pytest -q                           # should pass
```

## Running one config

```bash
python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml \
                   --model_config configs/model-config/course_project/Llama3.1-8B_inf.yaml
```

Results go to `output/LLM/`: `LLM_inference_results.txt` repeats the summary, and
`memory-summary/memory_capacity_comparison.txt` gives the prefill, decode and maximum peak memory
per GPU. The lines that matter on screen:

```
[decode] sample step 0: seq_len=1025, time=0.0121s
[decode] sample step 1023: seq_len=2048, time=0.0122s
[prefill] time: 0.0661s, [decode] time: 12.4618s, [total] time: 12.5279s
[kv-cache] prefill_store=0.1 GiB, decode_store=0.1 GiB, decode_fetch=192.0 GiB
LLM time to first token: 0.08s
Aggregate decode throughput tok/s (batch=1, replica_count=1): start=82.40, mid(token 512)=82.17, end=81.94
```

- `sample step`: one decode step (one new token for every sequence) at that context length.
- `prefill` processes the prompt once; `decode` generates all output tokens; time to first token
  is prefill plus the first decode step.
- `kv-cache`: key/value bytes written in prefill and decode and read in decode. `tok/s`: tokens
  per second over the whole batch at the start, middle and end of decoding.

## Configs

Put all your settings in the model config. The hardware configs are shared: do not edit them.

`configs/model-config/course_project/` holds the four project models, and
`configs/hardware-config/course_project/` the GPUs used in the course.

| Model config | What it is |
|---|---|
| `course_project/qwen3_30b_a3b_inf.yaml` | Qwen3-30B-A3B, mixture of experts (Project 1) |
| `course_project/gemma_3_4b_inf.yaml` | Gemma 3 4B text model with sliding window (Project 2) |
| `course_project/Llama3.1-8B_inf.yaml` | Llama-3.1-8B, dense (Project 3) |
| `course_project/mimo_7b_inf.yaml` | MiMo-7B base model, dense (Project 4) |
| `Llama3.1-70B_inf.yaml`, `Llama3.1-405B_inf.yaml` | larger dense Llama models |
| `DeepSeekV3_inf.yaml`, `GLM4.7_358B_inf.yaml` | large mixture-of-experts models |
| `minicpm3_4b_inf.yaml` | a small dense model with MLA attention |

| Hardware config | What it is |
|---|---|
| `course_project/a100_80GB_1gpu.yaml` | one A100 80 GB (all project evaluations) |
| `course_project/a100_80GB.yaml` | two A100 80 GB, tensor parallel (tp: 2) |
| `course_project/H100_SXM5_80GB.yaml` | one H100 SXM5 80 GB |
| `waferscale_20v100_80hbm.yaml` | 20 V100-class GPUs in one node, tensor parallel |

The Gemma file is refused until Project 2 is done; delete its `window:` block to run it as a dense
model. Units: in the YAML files `GB` means 2^30 bytes (as a bandwidth, 2^30 bytes per second);
latencies are in seconds.

## Changing the inputs

In the model YAML, under `model_param`: `global_batch_size` is the number of sequences served
together (B), `decode_len` the decode (output) tokens per sequence, and `seq_len` the prefill plus
decode tokens; to change only the output length, change both by the same amount. Under
`inference_param`, `sample_every: -1` (the default) prices only the first and last decode step;
`sample_every: N` also prices every Nth step.

Your own inputs (link bandwidth and latency, window size, block size, number of guesses, and so
on) go in a `project_param:` block in the model YAML; see H1 in [COURSE_README.md](COURSE_README.md).

## How a decode step is priced

1. `TimeCalculationLLMInference.calc_total_inference_time` (inference_timing.py) runs prefill
   and peak memory in `calc_time`, then decode in `calc_decode_time`, which hands over to
   `DecodeGraph.build_decode_graph` (simulate_inference_graph.py).
2. `build_decode_graph` picks the sampled steps (`_generate_sample_points`; by default only the
   first and last step), computes the GEMM shapes for the current context length
   (`llm_util.process_decode_gemm_shapes`, which calls `autoregressive_decoder_gemm`) and calls
   `_execute_decode_step`.
3. `_execute_decode_step` makes a fresh timing object and calls `prepare_decode_graphs`
   (inference_timing.py).
4. `prepare_decode_graphs` calls `_build_decode_transformer_results` for a dense layer and, for
   MoE models, an MoE layer. Each call returns a table of operations (`qkv_proj`, `attention`,
   `ffn1`, ...) and a `node_breakdown` holding the per-layer time `transformer_time_f` and the
   output-head time `linear_softmax_f`.
5. `_prepare_execution_graphs` (train_timing.py) turns these into a graph of layers
   (simulate_train_graph.py), and `LLMExecutionDispatcher.run` (llm_execution.py) returns the
   step time.
6. `_integrate_decode_samples` joins the sampled steps with straight lines (trapezoid rule) to
   get the total decode time.

Peak memory: `calc_time` calls `MemoryEstimator.build_memory_data` (memory_estimation.py) for
weights, KV cache and activations, then `simulate_peak`, which replays the layer graph
(simulate_train_graph.py). Going over the GPU's memory prints a warning; it does not stop the run.

</details>
