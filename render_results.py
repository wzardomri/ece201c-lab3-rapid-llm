#!/usr/bin/env python3
"""Regenerate the Project 1 presentation's figures, tables and claim data.

Usage:
    python render_results.py --results-dir results --output-dir presentation

This module reads generated CSV/JSON only. It never runs or changes the timing
model. PNG/SVG figures retain the presentation's plotted data and visual style.
CSV and Markdown tables retain the presentation's displayed rounding. Raw plot
data and numeric claims are also saved for independent inspection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter

INK, NAVY, TEAL, SLATE = "#112F39", "#0D3543", "#007E77", "#48626D"
BLUE, ORANGE, GRID = "#416CA5", "#A65C23", "#CDDBDC"
GIB, KIB, MIB = 1 << 30, 1 << 10, 1 << 20
# Fixed course model/experiment settings, rather than measured results.
LAYERS, HIDDEN, VALUE_BYTES = 48, 2048, 2
FAST_BW, FAST_ALPHA = 400.0, 1.0
INPUT_FILES = (
    "course_sweep.csv", "course_baseline.csv", "matched_batch.csv",
    "fabric_crossover.csv", "output_length_ablation.csv",
    "megascalelink_validation.csv", "koyeb_validation.csv",
    "model_checks.json", "published_validation.json",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def unique(rows, **criteria):
    def equal(a, b):
        if isinstance(b, (int, float)):
            return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)
        return a == b
    matches = [r for r in rows if all(equal(r[k], v) for k, v in criteria.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one result for {criteria}, found {len(matches)}")
    return matches[0]


def selected(rows, prompt, output, layout, mode="serial", bandwidth=FAST_BW, alpha=FAST_ALPHA):
    return unique(rows, prompt=prompt, output=output, layout=layout, mode=mode,
                  bandwidth_gb_s=bandwidth, message_latency_us=alpha)


def rate(rows, prompt, output, layout, mode="serial"):
    return float(selected(rows, prompt, output, layout, mode)["end_to_end_tokens_s"])


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)


def write_table(folder, stem, rows, caption):
    write_rows(folder / f"{stem}.csv", rows)
    text = [f"# {caption}", "", "| " + " | ".join(rows[0]) + " |",
            "| " + " | ".join("---" for _ in rows[0]) + " |"]
    for row in rows[1:]:
        text.append("| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |")
    (folder / f"{stem}.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def setup_plot_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 15,
        "text.color": INK, "axes.labelcolor": SLATE,
        "xtick.color": INK, "ytick.color": SLATE,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.edgecolor": GRID,
        "figure.facecolor": "none", "axes.facecolor": "none",
        "savefig.transparent": True, "svg.hashsalt": "ece201c-project1",
    })


def chart(height=3.81, right=.97, left=.09):
    fig, ax = plt.subplots(figsize=(11.83, height))
    fig.subplots_adjust(left=left, right=right, bottom=.15, top=.88)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.tick_params(axis="both", length=0, pad=8)
    return fig, ax


def save_chart(fig, folder, stem):
    fig.savefig(folder / f"{stem}.png", dpi=200)
    fig.savefig(folder / f"{stem}.svg", metadata={"Date": None})
    plt.close(fig)


def render_figures(course, cross, longer, checks, folder):
    setup_plot_style()
    cases = [(1024, 32), (1024, 128), (32768, 32), (32768, 128)]
    x = list(range(len(cases)))
    fig, ax = chart()
    ax.set_ylim(0, 1.17)
    ax.set_xlim(-.52, 3.57)
    ax.yaxis.set_major_locator(MultipleLocator(.25))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xticks(x, ["1K / 32", "1K / 128", "32K / 32", "32K / 128"])
    ax.axhline(1, color=NAVY, linewidth=1.9, linestyle="--")
    ax.text(3.53, 1.04, "Unified baseline", color=NAVY, ha="right", va="bottom", fontsize=14)
    plot_data = [["prompt", "output", "layout", "mode", "tokens_s", "relative_to_unified"]]
    for offset, layout, color, label in [(-.16, "P/D", BLUE, "P/D"), (.16, "P/A/F", TEAL, "P/A/F serial")]:
        rel = [rate(course, p, o, layout) / rate(course, p, o, "Unified") for p, o in cases]
        bars = ax.bar([v + offset for v in x], rel, width=.27, label=label, color=color)
        ax.bar_label(bars, labels=[f"{v:.0%}" for v in rel], padding=4, color=INK, fontsize=13)
        for (p, o), value in zip(cases, rel):
            plot_data.append([p, o, layout, "serial", rate(course, p, o, layout), value])
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, ncols=2,
              borderaxespad=0, fontsize=14, handlelength=1.1)
    save_chart(fig, folder, "course")
    write_rows(folder / "course_plot_data.csv", plot_data)

    # Slide 9: bars use explicitly sampled bandwidth categories.
    cross = sorted(cross, key=lambda r: float(r["bandwidth_gb_s"]))
    unified = float(checks["crossover_unified_tokens_s"])
    fig, ax = chart(3.78, right=.98, left=.12)
    x = list(range(len(cross)))
    labels = [f"{float(r['bandwidth_gb_s']):g}" for r in cross]
    values = [float(r["end_to_end_tokens_s"]) for r in cross]
    ax.set_xlim(-.55, len(x) - .45)
    ax.set_ylim(0, max(8700, max(values) * 1.1))
    ax.set_xticks(x, labels)
    ax.yaxis.set_major_locator(MultipleLocator(2000))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:,.0f}"))
    ax.axhline(unified, color=NAVY, linewidth=1.9, linestyle="--", label="Unified")
    ax.bar(x, values, color=[TEAL if b in ("5", "10") else "#81B3AC" for b in labels],
           width=.57, label="P/A/F serial")
    for bandwidth, label in [("5", "Below unified"), ("10", "Above unified")]:
        j = labels.index(bandwidth)
        ax.text(j + (-.15 if bandwidth == "5" else .15),
                values[j] + (530 if bandwidth == "5" else 210), label,
                ha="center", va="bottom", color=INK, fontsize=12.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, ncols=2,
              borderaxespad=0, fontsize=14, handlelength=1.8)
    save_chart(fig, folder, "fabric")
    write_rows(folder / "fabric_plot_data.csv", [["bandwidth_gb_s", "paf_serial_tokens_s", "unified_tokens_s"]] +
               [[r["bandwidth_gb_s"], float(r["end_to_end_tokens_s"]), unified] for r in cross])

    # Slide 10: equally spaced powers of four give the deck's log output axis.
    outs = [32, 128, 512, 2048]
    x = list(range(len(outs)))
    fig, ax = chart(3.86, right=.985, left=.085)
    ax.set_ylim(0, 2.4)
    ax.set_xlim(-.14, 4.85)
    ax.yaxis.set_major_locator(MultipleLocator(.5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
    ax.set_xticks(x, [f"{o:,}" for o in outs])
    ax.axhline(1, color=NAVY, linewidth=1.65, linestyle="--")
    ax.annotate("Unified 1.00×", xy=(3.0, 1), xytext=(3.20, .78),
                color=NAVY, va="center", fontsize=14,
                arrowprops={"arrowstyle": "-", "color": NAVY, "lw": .8})
    data = [["prompt", "output", "layout", "mode", "tokens_s", "relative_to_unified"]]
    for layout, mode, label, color, marker, label_offset in [
        ("P/D", "serial", "P/D", BLUE, "s", -.035),
        ("P/A/F", "two_microbatches", "P/A/F two microbatches", ORANGE, "^", .15),
        ("P/A/F", "serial", "P/A/F serial", TEAL, "o", 0),
    ]:
        rel = [rate(longer, 32768, o, layout, mode) / rate(longer, 32768, o, "Unified") for o in outs]
        ax.plot(x, rel, color=color, marker=marker, markersize=6.5, linewidth=2.2)
        ax.annotate(f"{label} {rel[-1]:.2f}×", xy=(x[-1], rel[-1]),
                    xytext=(3.20, rel[-1] + label_offset), color=color,
                    va="center", fontsize=13, weight="bold",
                    arrowprops={"arrowstyle": "-", "color": color, "lw": .8})
        for o, v in zip(outs, rel):
            data.append([32768, o, layout, mode, rate(longer, 32768, o, layout, mode), v])
    save_chart(fig, folder, "length")
    write_rows(folder / "length_plot_data.csv", data)


def render(results_dir, output_dir):
    results_dir, output_dir = Path(results_dir).resolve(), Path(output_dir).resolve()
    for name in INPUT_FILES:
        if not (results_dir / name).is_file():
            raise FileNotFoundError(results_dir / name)
    output_dir.mkdir(parents=True, exist_ok=True)
    course = read_csv(results_dir / "course_sweep.csv")
    baseline = read_csv(results_dir / "course_baseline.csv")
    matched = read_csv(results_dir / "matched_batch.csv")
    cross = read_csv(results_dir / "fabric_crossover.csv")
    longer = read_csv(results_dir / "output_length_ablation.csv")
    link = read_csv(results_dir / "megascalelink_validation.csv")
    compute = read_csv(results_dir / "koyeb_validation.csv")
    checks = json.loads((results_dir / "model_checks.json").read_text())
    validation = json.loads((results_dir / "published_validation.json").read_text())

    # Slide 3: allocations are the experiment design, weights come from outputs.
    full, attention, ffn = [checks[k] / 1e9 for k in
                            ("full_weight_bytes", "attention_weight_bytes", "ffn_weight_bytes")]
    write_table(output_dir, "slide03_placement", [
        ["Layout", "GPU assignment", "Weights on each decode GPU"],
        ["Unified", "8 × full-model workers", f"{full:.1f} GB full model + KV"],
        ["P/D", "2 prefill + 6 combined decode", f"{full:.1f} GB full model + KV"],
        ["P/A/F", "2 prefill + 3 attention + 3 FFN", f"{attention:.1f} GB on A + KV. {ffn:.1f} GB on F."],
    ], "Slide 3: worker placement and replicated weights")

    kv_kib = checks["kv_bytes_per_context_token"] / KIB
    one_way = HIDDEN * VALUE_BYTES
    total1 = 2 * LAYERS * one_way
    transfer_table = [
        ["Transfer", "Payload", "Example"],
        ["P to A", f"{kv_kib:g} KiB × prompt tokens per request", f"{checks['kv_bytes_per_context_token'] * 1024 / MIB:g} MiB for a 1K prompt"],
        ["A to F and back", f"2 × {LAYERS} layers × batch × {HIDDEN:,} × {VALUE_BYTES} B", f"{total1 / KIB:g} KiB per step at B = 1"],
        ["A to F and back", "Same expression at higher batch", f"{total1 * 64 / MIB:g} MiB per step at B = 64"],
    ]
    write_table(output_dir, "slide05_transfers", transfer_table, "Slide 5: prompt and decode transfers")
    link_table = [["Payload per peer", "Published median (µs)", "Model (µs)", "Error"]]
    for size in [32, 256, 512, 2048]:
        r = unique(link, kib_per_peer=size)
        link_table.append([f"{size:,} KiB", f"≈{float(r['published_us_approx']):g}",
                           f"{float(r['modeled_us']):.1f}", f"{float(r['signed_error_pct']):.1f}%"])
    write_table(output_dir, "slide06_link_validation", link_table, "Slide 6: held-out link measurements")

    baseline_table = [["Output tokens", "Stock ms/token", "A/F serial ms/token", "A/F ideal ms/token", "Max batch on A", "Max batch on F"]]
    for r in sorted(baseline, key=lambda x: int(x["output"])):
        baseline_table.append([r["output"], f"{float(r['stock_tpot_ms']):.2f}",
                               f"{float(r['serial_tpot_ms']):.2f}", f"{float(r['ideal_tpot_ms']):.2f}",
                               f"{int(r['attention_max_batch']):,}", f"{int(r['ffn_max_batch']):,}"])
    write_table(output_dir, "slide07_course_baseline", baseline_table, "Slide 7: prescribed fixed-batch decode")

    sweep_table = [["Prompt", "Layout", "Max batch/lane", "TTFT (s)", "Serial ms/token", "Ideal ms/token", "End-to-end tok/s"]]
    for prompt, prompt_label in [(1024, "1K"), (32768, "32K")]:
        for layout in ["Unified", "P/D", "P/A/F"]:
            r = selected(course, prompt, 128, layout)
            ideal = selected(course, prompt, 128, layout, "ideal") if layout == "P/A/F" else None
            sweep_table.append([prompt_label, layout, f"{int(r['batch']):,}", f"{float(r['ttft_ms']) / 1000:.2f}",
                                f"{float(r['tpot_ms']):.1f}", f"{float(ideal['tpot_ms']):.1f}" if ideal else "—",
                                f"{float(r['end_to_end_tokens_s']):,.1f}"])
    write_table(output_dir, "slide08_system_sweep", sweep_table, "Slide 8: selected eight-GPU system results")

    # Claims use raw model data, not values transcribed from the presentation.
    heldout = [r for r in link if r["fit_point"].lower() == "false"]
    link_mape = sum(abs(float(r["signed_error_pct"])) for r in heldout) / len(heldout)
    compute_mape = sum(abs(float(r["signed_error_pct"])) for r in compute) / len(compute)
    assert math.isclose(link_mape, validation["link_validation"]["heldout_mape_pct"], rel_tol=1e-12)
    assert math.isclose(compute_mape, validation["mape_pct"], rel_tol=1e-12)
    groups = defaultdict(list)
    for r in course:
        groups[tuple(r[k] for k in ("prompt", "output", "bandwidth_gb_s", "message_latency_us"))].append(r)
    unified_wins = sum(all(float(unique(rows, layout="Unified")["end_to_end_tokens_s"]) >=
                           float(r["end_to_end_tokens_s"]) - 1e-9 for r in rows) for rows in groups.values())
    fit = selected(course, 32768, 128, "P/A/F")
    batch = int(fit["batch"])
    resident_bytes = round(float(fit["decode_a_gb"]) * 1e9)
    bytes_per_request = (resident_bytes - checks["attention_weight_bytes"]) / batch
    fit_gib = (resident_bytes + checks["runtime_reserve_bytes"]) / GIB
    next_gib = (resident_bytes + bytes_per_request + checks["runtime_reserve_bytes"]) / GIB
    longest = rate(longer, 32768, 2048, "P/A/F")
    claims = {
        "settings": {"layers": LAYERS, "hidden_size": HIDDEN, "value_bytes": VALUE_BYTES,
                     "fast_link_gb_s": FAST_BW, "fast_link_startup_us": FAST_ALPHA},
        "slide04_memory": {"prompt": 32768, "output": 128, "max_attention_batch": batch,
                           "GiB_at_batch_including_reserve": fit_gib,
                           "GiB_at_next_batch_including_reserve": next_gib},
        "slide05": {"messages_per_step": 2 * LAYERS, "bytes_per_sequence_per_direction": one_way,
                    "roundtrip_ms_B1_100GBs_5us": 2 * LAYERS * 5e-3 + total1 / 100e9 * 1000,
                    "roundtrip_ms_B64_100GBs_5us": 2 * LAYERS * 5e-3 + total1 * 64 / 100e9 * 1000},
        "slide06": {"link_heldout_points": len(heldout), "link_mape_pct": link_mape,
                    "compute_cases": len(compute), "compute_mape_pct": compute_mape,
                    "compute_max_error_pct": max(abs(float(r["signed_error_pct"])) for r in compute)},
        "slide07": {"one_shot_prefill_peak_GiB": int(baseline[0]["prefill_peak_bytes"]) / GIB,
                    "prefill_fits": baseline[0]["prefill_fits"].lower() == "true"},
        "slide08": {"unified_wins": unified_wins, "cases": len(groups),
                    "pd_32K_decode_tokens_s": float(selected(course, 32768, 128, "P/D")["decode_tokens_s"]),
                    "paf_32K_decode_tokens_s": float(fit["decode_tokens_s"]),
                    "matched_batch": checks["matched_batch"],
                    "matched_pd_ms": float(selected(matched, 32768, 128, "P/D")["tpot_ms"]),
                    "matched_paf_ms": float(selected(matched, 32768, 128, "P/A/F")["tpot_ms"])},
        "slide09": {"break_even_gb_s": checks["serial_paf_break_even_gb_s"],
                    "break_even_tokens_s": checks["crossover_unified_tokens_s"],
                    "serial_ms_1K_128": float(selected(course, 1024, 128, "P/A/F")["tpot_ms"]),
                    "ideal_ms_1K_128": float(selected(course, 1024, 128, "P/A/F", "ideal")["tpot_ms"]),
                    "two_microbatches_ms_1K_128": float(selected(course, 1024, 128, "P/A/F", "two_microbatches")["tpot_ms"])},
        "slide10": {"output": 2048, "paf_serial_tokens_s": longest,
                    "serial_relative_to_unified": longest / rate(longer, 32768, 2048, "Unified"),
                    "serial_relative_to_pd": longest / rate(longer, 32768, 2048, "P/D"),
                    "two_microbatches_relative_to_unified": rate(longer, 32768, 2048, "P/A/F", "two_microbatches") / rate(longer, 32768, 2048, "Unified")},
    }
    (output_dir / "slide_claims.json").write_text(json.dumps(claims, indent=2, ensure_ascii=False) + "\n")
    render_figures(course, cross, longer, checks, output_dir)
    manifest = {
        "schema": "ece201c-project1-render.v1",
        "inputs": {name: hashlib.sha256((results_dir / name).read_bytes()).hexdigest() for name in INPUT_FILES},
        "outputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output_dir.iterdir())
                    if p.is_file() and p.name != "render_manifest.json"},
        "checks": {"unique_row_selections": True, "validation_mapes_recomputed": True,
                   "system_sweep_cases": len(groups), "unified_wins": unified_wins},
    }
    manifest_path = output_dir / "render_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent
    parser.add_argument("--results-dir", type=Path, default=base / "results")
    parser.add_argument("--output-dir", type=Path, default=base / "presentation")
    args = parser.parse_args(argv)
    manifest = render(args.results_dir, args.output_dir)
    print(f"Presentation figures, tables and numeric claims regenerated. Manifest: {manifest}")


if __name__ == "__main__":
    main()
