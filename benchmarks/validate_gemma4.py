"""Recompute Gemma 8K throughput from the published, rounded timings. CPU only."""

import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def need(ok, description):
    if not ok:
        raise ValueError(description)


def table(text, header):
    section = text.split(header, 1)[1].split("\n## ", 1)[0]
    rows = {}
    for line in section.splitlines():
        if not re.match(r"^\| [128] \| [013] \|", line):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        key = int(cells[0]), int(cells[1])
        need(key not in rows, f"duplicate configuration {key}")
        rows[key] = cells[2:]
    return rows


def main():
    report = (ROOT / "docs/GEMMA4_PERFORMANCE.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    estimates = table(report, "## 每路 8K 的短上下文配置")
    times = table(report, "## 逐轮计时")
    expected = {(1, 0), (1, 3), (2, 0), (2, 3), (8, 0)}
    need(set(estimates) == set(times) == expected, "missing Gemma configurations")
    checked = 0
    for key in sorted(expected):
        width, _ = key
        values = estimates[key]
        need(
            len(values) == 3 and int(values[2].replace(",", "")) == width * 129, "independent chain count"
        )
        ms = [tuple(map(float, cell.split("/"))) for cell in times[key] if cell != "—"]
        need(len(ms) == (3 if width == 8 else 5), f"round count {key}")
        need(all(len(pair) == 2 and min(pair) > 0 for pair in ms), "invalid timing")
        for i, count in enumerate((8192, 128)):
            rates = [1000 * width * count / pair[i] for pair in ms]
            observed = [float(x) for x in re.findall(r"[0-9]+\.[0-9]+", values[i].replace(",", ""))]
            calculated = [median(rates), min(rates), max(rates)]
            # 0.001 ms timing precision and 0.01 tok/s display precision.
            need(
                len(observed) == 3 and all(abs(a - b) <= 0.007 for a, b in zip(observed, calculated)),
                f"incorrect rate or range {key} column {i}",
            )
            if width != 8 or i == 1:
                need(f"{observed[0]:,.2f}" in readme, f"missing README median for {key}")
        checked += width * 129 * len(ms)
    print(f"PASS: 5 Gemma profiles, 23 trials and {checked:,} checked positions")


if __name__ == "__main__":
    main()
