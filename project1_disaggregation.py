"""ECE 201C Project 1: compose RAPID-LLM timings into P/A/F serving layouts.

Every worker is one GPU. RAPID supplies prefill and decode operator times.
This module assigns operators to workers and models the links between them.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import csv
from dataclasses import dataclass, replace
from functools import cache
from itertools import product
import json
import math
from pathlib import Path
import sys
import tempfile

import config
from inference_timing import TimeCalculationLLMInference

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "configs/model-config/course_project/qwen3_30b_a3b_inf.yaml"
HARDWARE = ROOT / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
GIB = 1024**3
PREFILL_CHUNK_LIMIT = 4

ATTENTION_OPS = ("qkv_proj", "attention", "output_proj", "layernorm1")
FFN_OPS = ("ffn1", "gelu", "ffn2", "layernorm2", "router", "moe_dispatch", "moe_combine")


@dataclass(frozen=True)
class Link:
    gbps: float  # Decimal gigabytes per second.
    alpha_us: float

    def seconds(self, payload_bytes: int) -> float:
        if self.gbps <= 0 or self.alpha_us < 0 or payload_bytes < 0:
            raise ValueError("Positive bandwidth, nonnegative latency and payload required")
        if payload_bytes == 0:
            return 0.0
        return self.alpha_us * 1e-6 + payload_bytes / (self.gbps * 1e9)


@dataclass(frozen=True)
class Layout:
    name: str
    unified: int = 0
    prefill: int = 0
    decode: int = 0
    attention: int = 0
    ffn: int = 0

    @property
    def lanes(self) -> int:
        return self.unified or self.decode or min(self.attention, self.ffn)


LAYOUTS = (
    Layout("Unified", unified=8),
    Layout("P/D", prefill=2, decode=6),
    Layout("P/A/F", prefill=2, attention=3, ffn=3),
)


@dataclass(frozen=True)
class DecodeTimes:
    attention_s: float
    ffn_s: float
    head_s: float

    def step(self, layers: int, transfer_s: float = 0, overlap: bool = False) -> float:
        if overlap:
            # Ideal steady-state interval, with independent A/F/link resources.
            return layers * max(self.attention_s, self.ffn_s, transfer_s) + self.head_s
        return layers * (self.attention_s + self.ffn_s + 2 * transfer_s) + self.head_s


def partition_decode_ops(ops, nodes) -> DecodeTimes:
    def total(names):
        return sum(ops[name].total_forward_time() for name in names if name in ops)

    attention_s = total(ATTENTION_OPS)
    # The node breakdown supplies the authoritative layer total. The op
    # table also contains nested detail that would be double-counted.
    ffn_s = nodes["transformer_time_f"] - attention_s
    if not math.isclose(ffn_s, total(FFN_OPS), rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError("Attention and FFN partitions do not match RAPID's layer total")
    return DecodeTimes(attention_s, ffn_s, nodes["linear_softmax_f"])


def integrate(samples: list[tuple[int, float]]) -> float:
    """RAPID's first-sample plus trapezoidal integration over zero-based steps."""
    return samples[0][1] + sum(
        (right - left) * (first + last) / 2
        for (left, first), (right, last) in zip(samples, samples[1:])
    )


class ProjectModel:
    def __init__(self, scratch: Path, *, reserve: int = GIB):
        self.scratch = scratch
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.log = sys.stdout
        self.hardware = config.parse_config(HARDWARE, "hardware")
        self.model = config.parse_config(MODEL, "LLM")
        self.capacity, self.reserve = self.hardware.tech_config.DRAM.size, reserve
        m = self.model.model_config
        self.layers, self.hidden, self.heads = m.num_layers, m.hidden_dim, m.num_heads
        self.kv_per_token = 2 * self.layers * m.attention.kv_heads * m.head_dim * 2
        self.activation_per_sequence = self.hidden * 2
        # Embedding, output head and final norm live with A. Expert weights and
        # router live with F. A single worker replicates its role's weights.
        attn_params = 2 * self.hidden * (m.num_heads + m.attention.kv_heads) * m.head_dim
        attn_params += self.hidden + 2 * m.head_dim
        ffn_params = 3 * self.hidden * m.moe.moe_intermediate_size * m.num_experts
        ffn_params += self.hidden * m.num_experts + self.hidden
        self.a_weights = 2 * (self.layers * attn_params + 2 * self.hidden * m.vocab_size + self.hidden)
        self.f_weights = 2 * self.layers * ffn_params
        self.full_weights = self.a_weights + self.f_weights

    def calculator(self, prompt: int, output: int, batch: int):
        model = replace(self.model, model_config=replace(
            self.model.model_config, seq_len=prompt + output, decode_len=output, global_batch_size=batch,
        ))
        return TimeCalculationLLMInference(self.hardware, model, "LLM", output_dir=str(self.scratch))

    @cache
    def prefill_profile(self, prompt: int, batch: int) -> tuple[float, int]:
        calculator = self.calculator(prompt, 0, batch)
        with redirect_stdout(self.log):
            time_s, _ = calculator.calc_time()
        return time_s, math.ceil(calculator.memory_peak_gb * GIB)

    @cache
    def prefill_capacity(self, prompt: int) -> int:
        # Admit up to four requests per prefill call. Stock RAPID peak memory
        # includes workspaces, so long prompts can reduce this limit.
        low = 0
        high = min(PREFILL_CHUNK_LIMIT, max(
            0, (self.capacity - self.reserve - self.full_weights) // (prompt * self.kv_per_token),
        ))
        while low < high:
            mid = (low + high + 1) // 2
            _, peak = self.prefill_profile(prompt, mid)
            if peak + self.reserve <= self.capacity:
                low = mid
            else:
                high = mid - 1
        return low

    @cache
    def max_batch(self, layout: Layout, prompt: int, output: int) -> int:
        cap = self.decode_capacity(prompt + output, bool(layout.attention))
        if not self.prefill_capacity(prompt):
            return 0
        if not layout.unified:
            return cap
        # Start at the decode limit. A smaller prefill chunk can leave room
        # for the already-computed KV of more requests on this same GPU.
        for batch in range(cap, 0, -1):
            if self.prefill_batch(prompt, batch, retain_kv=True) is not None:
                return batch
        return 0

    def decode_memory(self, context: int, split: bool) -> tuple[int, int, int, int]:
        """Return static and per-request decode memory of the two roles."""
        # Two attention score buffers, or one vocabulary logits buffer, plus
        # double buffering of the activation handed across the A/F boundary.
        a_scratch = max(4 * self.heads * context, 2 * self.model.model_config.vocab_size)
        a_scratch += 2 * self.activation_per_sequence
        m = self.model.model_config
        f_scratch = 6 * m.moe.top_k * m.moe.moe_intermediate_size + 2 * self.activation_per_sequence
        kv_bytes = self.kv_per_token * context
        if split:
            return self.a_weights, kv_bytes + a_scratch, self.f_weights, f_scratch
        return self.full_weights, kv_bytes + max(a_scratch, f_scratch), 0, 0

    def decode_capacity(self, context: int, split: bool) -> int:
        a, each_a, f, each_f = self.decode_memory(context, split)
        available = self.capacity - self.reserve
        return max(0, min((available - a) // each_a, (available - f) // each_f)
                   if split else (available - a) // each_a)

    @cache
    def decode_profile(self, prompt: int, output: int, batch: int) -> tuple[tuple[int, DecodeTimes], ...]:
        calculator = self.calculator(prompt, output, batch)
        stride = calculator.model.inference_sample_every
        if stride == -1:
            stride = output + 1
        steps = sorted({0, output - 1, *range(stride - 1, output, stride)})
        profiles = []
        for step in steps:
            with redirect_stdout(self.log):
                ops, nodes = calculator._build_decode_transformer_results(
                    batch_size=batch, total_seq_len=prompt + step + 1, use_moe_layer=True,
                )
            profiles.append((step, partition_decode_ops(ops, nodes)))
        return tuple(profiles)

    def prefill_batch(self, prompt: int, batch: int, *, retain_kv: bool) -> tuple[float, int, int] | None:
        largest_chunk = min(batch, self.prefill_capacity(prompt))
        kv_per_request = prompt * self.kv_per_token if retain_kv else 0
        for chunk in range(largest_chunk, 0, -1):
            full_chunks, remainder = divmod(batch, chunk)
            seconds, peak = self.prefill_profile(prompt, chunk)
            peak += (full_chunks - 1) * chunk * kv_per_request
            tail_seconds = 0
            if remainder:
                tail_seconds, tail_peak = self.prefill_profile(prompt, remainder)
                peak = max(peak, tail_peak + full_chunks * chunk * kv_per_request)
            if peak + self.reserve <= self.capacity:
                return seconds * full_chunks + tail_seconds, chunk, peak
        return None

    def evaluate(self, layout: Layout, prompt: int, output: int, link: Link,
                 mode: str = "serial", fixed_batch: int | None = None) -> dict:
        split = bool(layout.attention)
        max_batch = self.max_batch(layout, prompt, output)
        batch = max_batch if fixed_batch is None else fixed_batch
        if not 1 <= batch <= max_batch:
            raise ValueError(f"{layout.name} batch {batch} exceeds limit {max_batch}")

        # Two resident microbatches share the total batch in the memory-safe
        # sensitivity check. A single stream still pays its first-step latency.
        chunks = (batch,)
        if mode == "two_microbatches":
            if not split or batch < 2:
                raise ValueError("Overlap requires P/A/F and at least two requests")
            chunks = (batch // 2, batch - batch // 2)
        elif mode not in ("serial", "ideal") or (mode == "ideal" and not split):
            raise ValueError(f"Unsupported layout and timing mode: {layout.name}, {mode}")

        transfers = [link.seconds(b * self.activation_per_sequence) if split else 0 for b in chunks]
        profiles = [self.decode_profile(prompt, output, b) for b in chunks]
        serial_first = profiles[0][0][1].step(self.layers, transfers[0])
        # A pair of microbatches each consumes one service interval per
        # iteration. Sum both intervals for the per-request token cadence.
        step_times = [
            (group[0][0], sum(t.step(self.layers, tc, mode != "serial")
                              for (_, t), tc in zip(group, transfers)))
            for group in zip(*profiles)
        ]
        decode_seconds = integrate(step_times)
        prefill = self.prefill_batch(prompt, batch, retain_kv=bool(layout.unified))
        if prefill is None:
            raise ValueError(f"{layout.name} cannot prefill batch {batch} at {prompt} tokens")
        prefill_s, prefill_chunk, prefill_peak = prefill
        kv_bytes = 0 if layout.unified else batch * prompt * self.kv_per_token
        # One message per request, serialized on a worker's effective link.
        kv_s = batch * link.seconds(prompt * self.kv_per_token) if kv_bytes else 0
        prefill_rate = (layout.unified or layout.prefill) * batch * output / prefill_s
        decode_rate = layout.lanes * batch * output / decode_seconds
        kv_rate = min(layout.prefill, layout.lanes) * batch * output / kv_s if kv_s else math.inf
        if layout.unified:
            e2e_rate = layout.unified * batch * output / (prefill_s + decode_seconds)
            bottleneck = "shared prefill + decode"
        else:
            bottleneck, e2e_rate = min(
                (("prefill", prefill_rate), ("decode", decode_rate), ("KV transfer", kv_rate)),
                key=lambda item: item[1],
            )
        a, each_a, f, each_f = self.decode_memory(prompt + output, split)
        return {
            "layout": layout.name, "mode": mode, "prompt": prompt, "output": output,
            "bandwidth_gb_s": link.gbps, "message_latency_us": link.alpha_us,
            "batch": batch, "max_batch": max_batch, "prefill_chunk": prefill_chunk,
            "decode_lanes": layout.lanes, "prefill_ms": prefill_s * 1000,
            "ttft_ms": (prefill_s + kv_s + serial_first) * 1000,
            "tpot_ms": decode_seconds / output * 1000,
            "decode_tokens_s": decode_rate, "end_to_end_tokens_s": e2e_rate,
            "bottleneck": bottleneck, "kv_bytes": kv_bytes, "kv_ms": kv_s * 1000,
            "af_roundtrip_ms": 2 * self.layers * sum(transfers) * 1000,
            "prefill_peak_gb": prefill_peak / 1e9,
            "decode_a_gb": (a + batch * each_a) / 1e9,
            "decode_f_gb": (f + batch * each_f) / 1e9 if split else 0,
        }

    def verify_stock(self, prompt: int, output: int, batch: int) -> dict:
        calculator = self.calculator(prompt, output, batch)
        with redirect_stdout(self.log):
            native, _, native_samples = calculator.calc_decode_time()
        profile = self.decode_profile(prompt, output, batch)
        reconstructed = integrate([(i, times.step(self.layers)) for i, times in profile])
        sample_errors = [abs(times.step(self.layers) - sample.execution_time)
                         for (i, times), sample in zip(profile, native_samples, strict=True)
                         if i == sample.step_id]
        assert len(sample_errors) == len(profile)
        assert math.isclose(native, reconstructed, rel_tol=1e-10, abs_tol=1e-12)
        assert max(sample_errors) < 1e-10
        return {"prompt": prompt, "output": output, "batch": batch,
                "stock_decode_s": native, "reconstructed_s": reconstructed,
                "max_sample_error_s": max(sample_errors)}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def course_baseline(model: ProjectModel) -> list[dict]:
    """Run the two required fixed-batch A/F cases on the unmodified course A100."""
    params = model.model.project_param
    prompt = params["prompt_tokens"]
    batch = model.model.model_config.global_batch_size
    link = Link(params["bandwidth_gb_s"], params["message_latency_us"])
    prefill_s, prefill_bytes = model.prefill_profile(prompt, batch)
    tc = link.seconds(batch * model.activation_per_sequence)
    rows = []
    for output in params["output_lengths"]:
        profile = model.decode_profile(prompt, output, batch)
        stock = model.verify_stock(prompt, output, batch)
        serial_s = integrate([(step, times.step(model.layers, tc)) for step, times in profile])
        ideal_s = integrate([(step, times.step(model.layers, tc, overlap=True)) for step, times in profile])
        static_a, each_a, static_f, each_f = model.decode_memory(prompt + output, True)
        rows.append({
            "prompt": prompt, "output": output, "batch": batch,
            "bandwidth_gb_s": link.gbps, "message_latency_us": link.alpha_us,
            "capacity_bytes": model.capacity,
            "prefill_s": prefill_s, "prefill_peak_bytes": prefill_bytes,
            "prefill_fits": prefill_bytes <= model.capacity,
            "one_way_transfer_us": tc * 1e6,
            "stock_tpot_ms": stock["stock_decode_s"] * 1000 / output,
            "reconstructed_tpot_ms": stock["reconstructed_s"] * 1000 / output,
            "serial_tpot_ms": serial_s * 1000 / output, "ideal_tpot_ms": ideal_s * 1000 / output,
            "attention_static_bytes": static_a, "attention_bytes_per_request": each_a,
            "ffn_static_bytes": static_f, "ffn_bytes_per_request": each_f,
            "attention_max_batch": (model.capacity - static_a) // each_a,
            "ffn_max_batch": (model.capacity - static_f) // each_f,
        })
    return rows


def run(output: Path, *, sensitivities: bool = False) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rapid-project1-") as scratch, \
            (output / "rapid_trace.log").open("w", encoding="utf-8") as log:
        model = ProjectModel(Path(scratch))
        model.log = log
        write_csv(output / "course_baseline.csv", course_baseline(model))
        stock = [model.verify_stock(s, o, b) for s, o, b in ((1024, 32, 1), (32768, 128, 4))]
        assert model.kv_per_token * 1024 == 96 * 1024**2
        assert 2 * model.layers * 64 * model.activation_per_sequence == 24 * 1024**2
        assert math.isclose(2 * model.layers * Link(100, 5).seconds(64 * model.activation_per_sequence) * 1e6,
                            731.65824, rel_tol=1e-10)
        rows, fixed = [], []
        matched_batch = min(4, *(model.max_batch(layout, s, o)
                                for s, o, layout in product((1024, 32768), (32, 128), LAYOUTS)))
        for prompt, generation in product((1024, 32768), (32, 128)):
            print(f"Running prompt={prompt}, output={generation}", flush=True)
            for bw, alpha in product((25, 400), (1, 20)):
                link = Link(bw, alpha)
                for layout in LAYOUTS:
                    modes = ("serial", "ideal", "two_microbatches") if layout.attention else ("serial",)
                    for mode in modes:
                        rows.append(model.evaluate(layout, prompt, generation, link, mode))
                        if mode != "two_microbatches" or matched_batch >= 2:
                            fixed.append(model.evaluate(layout, prompt, generation, link, mode,
                                                        fixed_batch=matched_batch))
        write_csv(output / "course_sweep.csv", rows)
        write_csv(output / "matched_batch.csv", fixed)
        # Sweep output length at the fast fabric to isolate prefill amortization.
        long = [model.evaluate(layout, prompt, generation, Link(400, 1), mode)
                for prompt, generation, layout in product((1024, 32768), (32, 128, 512, 2048), LAYOUTS)
                for mode in (("serial", "ideal", "two_microbatches") if layout.attention else ("serial",))]
        write_csv(output / "output_length_ablation.csv", long)
        fabric = [model.evaluate(LAYOUTS[-1], prompt, 128, Link(bw, alpha), mode)
                  for prompt, bw, alpha, mode in product(
                      (1024, 32768), (25, 100, 400), (1, 5, 20, 80),
                      ("serial", "ideal", "two_microbatches"))]
        write_csv(output / "fabric_ablation.csv", fabric)
        # Extend the range beyond the assignment endpoints to find the
        # network crossover for a workload where serial P/A/F can win.
        reference_rate = model.evaluate(LAYOUTS[0], 1024, 512, Link(400, 20))["end_to_end_tokens_s"]
        fabric_crossover = [
            model.evaluate(LAYOUTS[-1], 1024, 512, Link(bw, 20), "serial")
            for bw in (0.5, 1, 2, 5, 10, 25, 100, 400)
        ]
        write_csv(output / "fabric_crossover.csv", fabric_crossover)
        low, high = 0.5, 400.0
        assert fabric_crossover[0]["end_to_end_tokens_s"] < reference_rate
        assert fabric_crossover[-1]["end_to_end_tokens_s"] > reference_rate
        for _ in range(36):
            mid = (low + high) / 2
            result = model.evaluate(LAYOUTS[-1], 1024, 512, Link(mid, 20), "serial")
            if result["end_to_end_tokens_s"] < reference_rate:
                low = mid
            else:
                high = mid
        assumptions = {
            "capacity_bytes": model.capacity, "runtime_reserve_bytes": model.reserve,
            "attention_weight_bytes": model.a_weights, "ffn_weight_bytes": model.f_weights,
            "full_weight_bytes": model.full_weights, "kv_bytes_per_context_token": model.kv_per_token,
            "prefill_chunk_limit": PREFILL_CHUNK_LIMIT, "matched_batch": matched_batch,
            "prefill_max_chunks": {s: model.prefill_capacity(s) for s in (1024, 32768)},
            "colocation_checks": stock, "course_rows": len(rows), "matched_batch_rows": len(fixed),
            "output_ablation_rows": len(long), "fabric_ablation_rows": len(fabric),
            "serial_paf_break_even_gb_s": (low + high) / 2,
            "crossover_unified_tokens_s": reference_rate,
        }
        (output / "model_checks.json").write_text(json.dumps(assumptions, indent=2) + "\n")
        print(json.dumps(assumptions, indent=2))
        if sensitivities:
            from sensitivity_studies import run_studies
            run_studies(model, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("project1_results"))
    parser.add_argument("--sensitivities", action="store_true",
                        help="Also run alternate-hardware and expert-launch sensitivity studies")
    args = parser.parse_args()
    run(args.output.resolve(), sensitivities=args.sensitivities)
