"""Hardware and expert-launch sensitivity studies for the Lab 3 model.

The grouped case removes repeated expert-GEMM launch overhead only. It keeps
RAPID's GEMM shapes, routing padding, memory traffic and workspace estimates.
This is an analytical sensitivity check of that assumption.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import csv
from dataclasses import replace
from functools import cache
from itertools import product
import json
import math
from pathlib import Path
import tempfile

import config
from inference_timing import TimeCalculationLLMInference
from project1_disaggregation import (
    HARDWARE, LAYOUTS, Link, ProjectModel, ROOT, integrate,
    partition_decode_ops, write_csv,
)


GPU_CONFIGS = {
    "A100": HARDWARE,
    "H100": ROOT / "configs/hardware-config/course_project/H100_SXM5_80GB.yaml",
}
FABRIC_SAMPLES = (0.5, 1, 2, 5, 10, 25, 100, 400)


def launch_saving(model: ProjectModel, hardware) -> float:
    """Replace E expert launches with one launch for each of two GEMMs."""
    experts = model.model.model_config.num_experts
    return 2 * (experts - 1) * hardware.sw_config.kernel_launch_overhead


class GroupedLaunchModel(ProjectModel):
    """Reuse the baseline model with a fixed expert-launch deduction."""

    def __init__(self, baseline: ProjectModel):
        super().__init__(baseline.scratch, reserve=baseline.reserve)
        self.baseline = baseline
        self.log = baseline.log
        self.saving = launch_saving(baseline, baseline.hardware)

    @cache
    def prefill_profile(self, prompt: int, batch: int) -> tuple[float, int]:
        seconds, peak = self.baseline.prefill_profile(prompt, batch)
        adjusted = seconds - self.layers * self.saving
        if adjusted <= 0:
            raise ValueError("Expert-launch deduction exceeds the prefill time")
        return adjusted, peak

    @cache
    def decode_profile(self, prompt: int, output: int, batch: int):
        profile = self.baseline.decode_profile(prompt, output, batch)
        if any(times.ffn_s <= self.saving for _, times in profile):
            raise ValueError("Expert-launch deduction exceeds the FFN time")
        return tuple((step, replace(times, ffn_s=times.ffn_s - self.saving))
                     for step, times in profile)


class HardwareStudies:
    """Price each role on the course GPU configurations without editing them."""

    def __init__(self, baseline: ProjectModel):
        self.baseline = baseline

    @cache
    def hardware(self, gpu: str, hbm_scale: float = 1, launch_s: float | None = None):
        hardware = config.parse_config(GPU_CONFIGS[gpu], "hardware")
        dram = replace(hardware.tech_config.DRAM,
                       bandwidth=hardware.tech_config.DRAM.bandwidth * hbm_scale)
        hardware = replace(hardware, tech_config=replace(hardware.tech_config, DRAM=dram))
        if launch_s is not None:
            hardware = replace(hardware, sw_config=replace(hardware.sw_config,
                                                         kernel_launch_overhead=launch_s))
        return hardware

    @cache
    def profile(self, gpu: str, hbm_scale: float, prompt: int, output: int,
                batch: int, launch_s: float | None = None):
        hardware = self.hardware(gpu, hbm_scale, launch_s)
        model = self.baseline.model
        model = replace(model, model_config=replace(
            model.model_config, seq_len=prompt + output, decode_len=output, global_batch_size=batch,
        ))
        calculator = TimeCalculationLLMInference(hardware, model, "LLM",
                                                output_dir=str(self.baseline.scratch))
        result = []
        for step in sorted({0, output - 1}):
            with redirect_stdout(self.baseline.log):
                ops, nodes = calculator._build_decode_transformer_results(
                    batch_size=batch, total_seq_len=prompt + step + 1, use_moe_layer=True,
                )
            result.append((step, partition_decode_ops(ops, nodes)))
        return tuple(result)

    def timing(self, a_gpu: str, f_gpu: str, f_hbm_scale: float, grouped: bool,
               prompt: int, output: int, batch: int) -> dict:
        a_profile = self.profile(a_gpu, 1, prompt, output, batch)
        f_profile = self.profile(f_gpu, f_hbm_scale, prompt, output, batch)
        saving = launch_saving(self.baseline, self.hardware(f_gpu, f_hbm_scale)) if grouped else 0
        profile = [(i, replace(a, ffn_s=f.ffn_s - saving))
                   for (i, a), (_, f) in zip(a_profile, f_profile, strict=True)]
        if any(t.ffn_s <= 0 for _, t in profile):
            raise ValueError("Expert-launch deduction exceeds the FFN time")
        params = self.baseline.model.project_param
        link = Link(params["bandwidth_gb_s"], params["message_latency_us"])
        tc = link.seconds(batch * self.baseline.activation_per_sequence)
        a = integrate([(i, t.attention_s) for i, t in profile]) / output
        f = integrate([(i, t.ffn_s) for i, t in profile]) / output
        return {
            "avg_attention_ms_per_layer": a * 1000,
            "avg_ffn_ms_per_layer": f * 1000,
            "transfer_ms_one_way": tc * 1000,
            "serial_ms_per_token": integrate([(i, t.step(self.baseline.layers, tc))
                                               for i, t in profile]) * 1000 / output,
            "ideal_ms_per_token": integrate([(i, t.step(self.baseline.layers, tc, overlap=True))
                                              for i, t in profile]) * 1000 / output,
            "ideal_limit": max((a, "attention"), (f, "FFN"), (tc, "link"))[1],
        }

    def hardware_rows(self) -> list[dict]:
        params = self.baseline.model.project_param
        prompt = params["prompt_tokens"]
        batch = self.baseline.model.model_config.global_batch_size
        choices = (("A100", 1), ("H100", 1), ("A100", 2), ("A100", 4))
        rows = []
        for output, a_gpu, (f_gpu, scale), grouped in product(
                params["output_lengths"], GPU_CONFIGS, choices, (False, True)):
            rows.append({
                "batch": batch, "prompt": prompt, "output": output,
                "a_gpu": a_gpu, "f_gpu": f_gpu, "f_hbm_scale": scale,
                "f_kernels": "grouped" if grouped else "per-expert",
                **self.timing(a_gpu, f_gpu, scale, grouped, prompt, output, batch),
            })
        return rows

    def batch_rows(self) -> tuple[list[dict], dict]:
        params = self.baseline.model.project_param
        prompt, output = params["prompt_tokens"], max(params["output_lengths"])
        static_a, each_a, static_f, each_f = self.baseline.decode_memory(prompt + output, True)
        rows, transitions = [], {}
        for gpu, grouped in product(GPU_CONFIGS, (False, True)):
            capacity = self.hardware(gpu).tech_config.DRAM.size
            maximum = min((capacity - static_a) // each_a, (capacity - static_f) // each_f)
            kernels = "grouped" if grouped else "per-expert"
            batches = {1, 8, 16, 32, 64, 128, 192, 256, maximum}
            timings = {b: self.timing(gpu, gpu, 1, grouped, prompt, output, b)
                       for b in sorted(batches) if b <= maximum}
            f_batches = [b for b, t in timings.items() if t["ideal_limit"] == "FFN"]
            a_batches = [b for b, t in timings.items() if t["ideal_limit"] == "attention"]
            bracket = None
            if f_batches and a_batches:
                high = min(a_batches)
                low = max(b for b in f_batches if b < high)
                while high - low > 1:
                    mid = (low + high) // 2
                    timings[mid] = self.timing(gpu, gpu, 1, grouped, prompt, output, mid)
                    if timings[mid]["ideal_limit"] == "attention":
                        high = mid
                    else:
                        low = mid
                batches.update((low, high))
                assert timings[low]["ideal_limit"] == "FFN"
                assert timings[high]["ideal_limit"] == "attention"
                bracket = {"lower_batch": low, "lower_limit": "FFN",
                           "upper_batch": high, "upper_limit": "attention"}
            transitions[f"{gpu} {kernels}"] = {
                "max_batch": maximum, "adjacent_transition": bracket,
                "scope": "Sampled batch sweep with bisection of its first bracketed transition.",
            }
            for batch in sorted(b for b in batches if b <= maximum):
                timing = timings[batch]
                rows.append({
                    "gpu": gpu, "f_kernels": kernels, "batch": batch,
                    "prompt": prompt, "output": output, **timing,
                    "ideal_tokens_s": 1000 * batch / timing["ideal_ms_per_token"],
                })
        return rows, transitions

    def launch_checks(self) -> dict:
        params = self.baseline.model.project_param
        prompt = params["prompt_tokens"]
        batch = self.baseline.model.model_config.global_batch_size
        original = self.profile("A100", 1, prompt, 1, batch)[0][1].ffn_s
        no_launch = self.profile("A100", 1, prompt, 1, batch, 0.0)[0][1].ffn_s
        delay = self.baseline.hardware.sw_config.kernel_launch_overhead
        launches = (original - no_launch) / delay
        prefill_launches = {}
        for experts in (128, 64):
            base = self.baseline.model
            model = replace(base, model_config=replace(
                base.model_config, seq_len=1024, decode_len=0, global_batch_size=1,
                moe=replace(base.model_config.moe, num_experts=experts),
            ))
            times = []
            for overhead in (delay, 0.0):
                calculator = TimeCalculationLLMInference(
                    self.hardware("A100", 1, overhead), model, "LLM",
                    output_dir=str(self.baseline.scratch),
                )
                with redirect_stdout(self.baseline.log):
                    times.append(calculator.calc_time()[0])
            prefill_launches[str(experts)] = (times[0] - times[1]) / delay
        assert math.isclose(launches, round(launches), abs_tol=1e-7)
        assert math.isclose(prefill_launches["128"] - prefill_launches["64"],
                            self.baseline.layers * 2 * (128 - 64), abs_tol=1e-7)
        return {"ffn_kernel_launches_per_layer": launches,
                "launch_delay_us": delay * 1e6,
                "removed_launches_per_layer": 2 * (self.baseline.model.model_config.num_experts - 1),
                "removed_ms_per_layer": launch_saving(self.baseline, self.baseline.hardware) * 1000,
                "prefill_launches_by_experts": prefill_launches}


def unified_wins(rows: list[dict]) -> int:
    cases = {}
    for row in rows:
        key = tuple(row[k] for k in ("prompt", "output", "bandwidth_gb_s", "message_latency_us"))
        cases.setdefault(key, []).append(row)
    return sum(max(group, key=lambda r: r["end_to_end_tokens_s"])["layout"] == "Unified"
               for group in cases.values())


def verify_studies(output: Path) -> None:
    """Check the saved hardware, batch and grouped-launch comparisons."""
    def read(name):
        with (output / name).open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    checks = json.loads((output / "sensitivity_checks.json").read_text())
    hardware = read("hardware_whatif.csv")
    batches = read("batch_whatif.csv")
    grouped = read("grouped_kernel_check.csv")
    assert len(hardware) == checks["counts"]["hardware_rows"] == 32
    assert len(batches) == checks["counts"]["batch_rows"]
    assert len(grouped) == checks["counts"]["grouped_rows"] == 101
    assert [sum(r["study"] == kind for r in grouped)
            for kind in ("sweep", "output_length", "fabric_crossover")] == [80, 12, 9]
    key = lambda r: (r["output"], r["a_gpu"], r["f_gpu"], r["f_hbm_scale"], r["f_kernels"])
    by_key = {key(r): r for r in hardware}
    assert len(by_key) == len(hardware)
    for row in hardware:
        assert (int(row["batch"]), int(row["prompt"])) == (32, 2048)
        a, f, tc = [float(row[k]) for k in ("avg_attention_ms_per_layer",
                                           "avg_ffn_ms_per_layer", "transfer_ms_one_way")]
        serial, ideal = [float(row[k]) for k in ("serial_ms_per_token", "ideal_ms_per_token")]
        assert min(a, f, tc) > 0 and row["ideal_limit"] == "FFN" and f > a
        assert math.isclose(tc, 0.00631072)
        assert math.isclose(serial - ideal, 48 * (a + 2 * tc), rel_tol=1e-9)
        if row["f_kernels"] == "grouped":
            stock = by_key[(*key(row)[:-1], "per-expert")]
            assert math.isclose(float(stock["avg_attention_ms_per_layer"]), a)
            removed = checks["launch_checks"]["removed_launches_per_layer"]
            saving = removed * checks["gpu_launch_delays_us"][row["f_gpu"]] / 1000
            assert math.isclose(float(stock["avg_ffn_ms_per_layer"]) - f, saving)
    for row in batches:
        a, f = [float(row[k]) for k in ("avg_attention_ms_per_layer", "avg_ffn_ms_per_layer")]
        assert row["ideal_limit"] == ("attention" if a >= f else "FFN")
        assert math.isclose(float(row["ideal_tokens_s"]),
                            int(row["batch"]) * 1000 / float(row["ideal_ms_per_token"]))
    for name, transition in checks["batch_transitions"].items():
        bracket = transition["adjacent_transition"]
        if bracket is None:
            continue
        assert bracket["upper_batch"] == bracket["lower_batch"] + 1
        gpu, kernels = name.split()
        for side in ("lower", "upper"):
            row, = [r for r in batches if (r["gpu"], r["f_kernels"], int(r["batch"])) ==
                    (gpu, kernels, bracket[f"{side}_batch"])]
            assert row["ideal_limit"] == bracket[f"{side}_limit"]
    fabric = checks["grouped_fabric_crossover"]
    assert fabric["maximum_sampled_paf_tokens_s"] <= fabric["paf_tokens_s_infinite_bandwidth_limit"]
    assert fabric["no_crossover_even_with_infinite_bandwidth"] == (
        fabric["paf_tokens_s_infinite_bandwidth_limit"] < fabric["unified_tokens_s"])
    print("PASS: alternate hardware, adjacent batch transitions and grouped-launch sensitivities", flush=True)


def run_studies(baseline: ProjectModel, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    print("Checking alternate A/F hardware and expert-launch assumptions", flush=True)
    hardware = HardwareStudies(baseline)
    hardware_rows = hardware.hardware_rows()
    write_csv(output / "hardware_whatif.csv", hardware_rows)
    batch_rows, transitions = hardware.batch_rows()
    write_csv(output / "batch_whatif.csv", batch_rows)
    grouped = GroupedLaunchModel(baseline)
    rows = []
    for prompt, tokens, bandwidth, latency in product((1024, 32768), (32, 128), (25, 400), (1, 20)):
        for layout in LAYOUTS:
            modes = ("serial", "ideal", "two_microbatches") if layout.attention else ("serial",)
            for mode in modes:
                rows.append({"study": "sweep", **grouped.evaluate(
                    layout, prompt, tokens, Link(bandwidth, latency), mode)})
    rows.extend({"study": "output_length", **grouped.evaluate(layout, 32768, tokens, Link(400, 1))}
                for tokens, layout in product((32, 128, 512, 2048), LAYOUTS))
    crossover = [{"study": "fabric_crossover", **grouped.evaluate(
        LAYOUTS[0], 1024, 512, Link(400, 20))}]
    crossover.extend({"study": "fabric_crossover", **grouped.evaluate(
        LAYOUTS[-1], 1024, 512, Link(bandwidth, 20))} for bandwidth in FABRIC_SAMPLES)
    rows.extend(crossover)
    write_csv(output / "grouped_kernel_check.csv", rows)
    reference = crossover[0]["end_to_end_tokens_s"]
    maximum_sampled = max(r["end_to_end_tokens_s"] for r in crossover[1:])
    roof = grouped.evaluate(LAYOUTS[-1], 1024, 512, Link(1e30, 20))["end_to_end_tokens_s"]
    stock_rows = [baseline.evaluate(layout, prompt, tokens, Link(bandwidth, latency), mode)
                  for prompt, tokens, bandwidth, latency in product((1024, 32768), (32, 128), (25, 400), (1, 20))
                  for layout in LAYOUTS
                  for mode in (("serial", "ideal", "two_microbatches") if layout.attention else ("serial",))]
    checks = {
        "study_origin": "https://github.com/alexjzhang/Rapid-LLM/tree/ae9809efea19c366fe1c7cf1f0fff085ca0168b7",
        "hypothesis": "Two grouped GEMM launches per FFN layer, with the remaining RAPID costs retained.",
        "limitations": "Analytical launch-only deduction. Grouped GEMM efficiency, routing padding, memory traffic, workspace, scheduling and contention are not remeasured.",
        "launch_checks": hardware.launch_checks(),
        "gpu_launch_delays_us": {gpu: hardware.hardware(gpu).sw_config.kernel_launch_overhead * 1e6
                                  for gpu in GPU_CONFIGS},
        "batch_transitions": transitions,
        "unified_wins_of_16": {"per-expert": unified_wins(stock_rows),
                                "grouped": unified_wins([r for r in rows if r["study"] == "sweep"])},
        "grouped_fabric_crossover": {
            "prompt": 1024, "output": 512, "message_latency_us": 20,
            "tested_bandwidth_gb_s": list(FABRIC_SAMPLES),
            "unified_tokens_s": reference, "maximum_sampled_paf_tokens_s": maximum_sampled,
            "paf_tokens_s_infinite_bandwidth_limit": roof,
            "crossover_in_tested_range": maximum_sampled >= reference,
            "no_crossover_even_with_infinite_bandwidth": roof < reference,
        },
        "counts": {"hardware_rows": len(hardware_rows), "batch_rows": len(batch_rows),
                   "grouped_rows": len(rows)},
    }
    (output / "sensitivity_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    verify_studies(output)
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rapid-sensitivity-") as scratch, \
            (output / "sensitivity_trace.log").open("w", encoding="utf-8") as log:
        baseline = ProjectModel(Path(scratch))
        baseline.log = log
        run_studies(baseline, output)
