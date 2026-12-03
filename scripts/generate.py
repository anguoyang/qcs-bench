#!/usr/bin/env python3
"""Generate the leaderboard tables in README.md from data/leaderboard.json.

The JSON file is the single source of truth; numbers are never hand-edited
in the README. Run: python3 scripts/generate.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "data" / "leaderboard.json").read_text())

DEVICES = DATA["devices"]


def fmt(v):
    return "—" if v is None else f"{v:.2f}"


def table_for(model):
    lines = [
        f"### {model['model_full']}",
        "",
        f"Input {model['input']} · COCO mAP {model['coco_map'] if model['coco_map'] is not None else '—'}",
        "",
        "| Device | Runtime | Precision | Latency (estimate / median) | NPU layers |",
        "|---|---|---|---|---|",
    ]
    for c in model["cells"]:
        dev = DEVICES[c["device"]]["name"]
        lat = f"{fmt(c['latency_ms_estimate'])} ms" + (
            f" / {fmt(c['latency_ms_median'])} ms"
            if c["latency_ms_median"] is not None
            else ""
        )
        npu = (
            f"{c['layers_npu']}/{c['layers_total']}"
            if c["layers_total"] is not None
            else "—"
        )
        note = f" — {c['notes']}" if c["notes"] else ""
        lines.append(
            f"| {dev} | {c['runtime']} | {c['precision']} | {lat} | {npu} |{note}"
        )
    lines.append("")
    return "\n".join(lines)


def genai_table_for(model):
    def g(v):
        return "UNKNOWN" if v is None else f"{v:.2f}"

    lines = [
        f"### {model['model_full']}",
        "",
        f"Checkpoint {model['checkpoint']}",
        "",
    ]
    if model.get("card"):
        lines += [
            f"Model card: [huggingface.co/anguoyang/{model['card']}]"
            f"(https://huggingface.co/anguoyang/{model['card']})",
            "",
        ]
    lines += [
        "| Device | Runtime | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) |",
        "|---|---|---|---|---|",
    ]
    for c in model["cells"]:
        dev = DEVICES[c["device"]]["name"]
        job = f" ([job]({c['job']}))" if c.get("job") else ""
        note = f" — {c['notes']}" if c.get("notes") else ""
        lines.append(
            f"| {dev} | {c['runtime']} | {g(c['prefill_tok_s'])} | "
            f"{g(c['decode_tok_s'])} | {g(c['ttft_ms'])} |{job}{note}"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    md = [
        "# qcs-bench",
        "",
        "Public models × Qualcomm silicon, measured the same way every time. "
        "Answers two questions: which model to pick, and how fast it runs on "
        "your QCS / Snapdragon chip.",
        "",
        "Sister repo of [rk-bench](https://github.com/anguoyang/rk-bench), "
        "same rules: one measurement protocol, one JSON source of truth, "
        "failures recorded as UNKNOWN, never filled in.",
        "",
        "**The evidence:** 39 models across 13 task categories, measured on two "
        "devices under one protocol. Every cell carries its Workbench job ID; "
        "a cell that fails is recorded as UNKNOWN with the reason, never "
        "filled in from another cell.",
        "",
        "## Leaderboard",
        "",
    ]
    for m in DATA["entries"]:
        if m.get("task") != "genai":
            md.append(table_for(m))
    genai = [m for m in DATA["entries"] if m.get("task") == "genai"]
    if genai:
        md.append("## GenAI — LLMs on device")
        md.append("")
        md.append(
            "Tokens per second measured on real devices via Qualcomm AI Hub "
            "Workbench profile jobs. Runtime labels the execution path "
            "(genie = QNN/Genie context binary; geniex_llamacpp = GGUF via "
            "llama.cpp) — they are different stacks and are never merged "
            "into one number."
        )
        md.append("")
        for m in genai:
            md.append(genai_table_for(m))
    md.append("## Why the same model can be 27x faster")
    md.append("")
    md.append(
        "YOLOv11-N on the RB3 (QCS6490): 134.7 ms with the default TFLite "
        "float path, 5.03 ms with w8a8 + precompiled QNN — same model, same "
        "chip. Most published numbers are the slow path. This repo exists so "
        "you pick the fast one on purpose."
    )
    md.append("")
    md.append("## Evaluation requests")
    md.append("")
    md.append(
        "Need a model measured on QCS6490 for your own product, or help "
        "reproducing a number published here? Evaluation requests: "
        "https://site-ai-gateway.com/solutions/evaluation/ "
        "(handled by MicroMotion Labs, https://github.com/micromotion-labs)"
    )
    md.append("")
    md.append("## Measurement protocol (v1.0)")
    md.append("")
    md.append(f"- Devices: {', '.join(d['name'] + ' (' + d['chipset'] + ')' for d in DEVICES.values())}, via Qualcomm AI Hub Workbench cloud devices.")
    md.append(f"- Runtimes: {', '.join(DATA['protocol']['runtimes'])}; precisions: {', '.join(DATA['protocol']['precisions'])}.")
    md.append(f"- {DATA['protocol']['timing']}")
    md.append(f"- {DATA['protocol']['calibration']}")
    md.append(f"- {DATA['protocol']['failures']}")
    md.append(f"- Layer split: {DATA['protocol']['layer_split']}.")
    md.append("")
    md.append("## Related projects")
    md.append("")
    md.append("- [rk-bench](https://github.com/anguoyang/rk-bench) — the flagship leaderboard: RK3588 latency table plus the cross-chip GenAI table (RK3588 + QCS6490), failures included")
    md.append("- [qcs-model-zoo](https://github.com/anguoyang/qcs-model-zoo) — index of every measured model card on Hugging Face")
    md.append("- [qcs-doctor](https://github.com/anguoyang/qcs-doctor) — pre-flight checks for the Qualcomm AI Hub conversion path, built from these failure records")
    md.append("")
    (ROOT / "README.md").write_text("\n".join(md), encoding="utf-8")
    print(f"README.md regenerated from data/leaderboard.json ({len(DATA['entries'])} models)")


if __name__ == "__main__":
    main()
