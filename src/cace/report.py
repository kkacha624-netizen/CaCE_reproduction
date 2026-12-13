"""Render benchmark JSON directories as a standalone HTML report."""
import argparse
import json
import math
import statistics
from html import escape
from pathlib import Path


def read_runs(folder):
    runs = {}
    for path in sorted(Path(folder).glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8-sig"))
        opt = row["options"]
        if opt.get("mode") != "benchmark":
            continue
        key = opt["batch"]
        if key in runs or key < 1:
            raise ValueError(f"duplicate or invalid batch in {path}")
        times = row["batch"]["seconds"]
        if len(times) != opt["repeat"] or not times or not all(
                math.isfinite(t) and t > 0 for t in times):
            raise ValueError(f"invalid timings in {path}")
        if not all(0 <= row[k] <= 1e-5 for k in ("max_abs", "effect_error")):
            raise ValueError(f"failed accuracy check in {path}")
        if not 0 < row["checked_pairs"] <= opt["pairs"] or row["images"] != 2 * opt["pairs"]:
            raise ValueError(f"invalid sample count in {path}")
        row["rate"] = row["images"] / statistics.median(times)
        runs[key] = row
    if not runs:
        raise ValueError(f"no benchmark JSON in {folder}")
    return runs


def render(baseline, candidate=None, batches=None):
    groups = [("基準", read_runs(baseline))]
    if candidate:
        groups.append(("候補", read_runs(candidate)))
    if batches:
        groups = [(name, {b: runs[b] for b in batches}) for name, runs in groups]
    base = groups[0][1]
    first = next(iter(base.values()))
    rows = []
    notes = []
    peak = max(r["rate"] for _, runs in groups for r in runs.values())
    for label, runs in groups:
        sample = next(iter(runs.values()))
        for r in runs.values():
            for key in ("model_sha256", "input_sha256", "images", "dtype", "checked_pairs"):
                if r[key] != first[key]:
                    raise ValueError(f"incompatible {key}")
            for key in ("warmup", "repeat", "dataset", "model"):
                if r["options"][key] != first["options"][key]:
                    raise ValueError(f"incompatible {key}")
            for key in ("hardware", "torch", "commit"):
                if r.get(key) != sample.get(key):
                    raise ValueError(f"mixed {key} within {label}")
        if set(runs) != set(base):
            raise ValueError("batch sets differ")
        notes.append(escape(f"{label}　{sample['hardware']} · PyTorch {sample['torch']} · {sample.get('commit')}"))
    for size in sorted(base):
        for label, runs in groups:
            r = runs[size]
            batch = r["batch"]
            rate = r["rate"]
            seconds = batch["seconds"]
            memory = batch["peak_bytes"]
            mib = "—" if memory is None else f"{memory / 2**20:.1f}"
            ratio = "—" if label == "基準" else f"{rate/base[size]['rate']:.3f}×"
            points = " ".join(f"{1000*t:.2f}" for t in seconds)
            rows.append(f"""<tr><td>{int(size)}</td><td>{label}</td>
            <td><div class="bar" style="--w:{100*rate/peak:.2f}%">{rate:,.1f}</div></td>
            <td>{ratio}</td><td>{mib}</td><td>{statistics.median(seconds)*1000:.2f}</td>
            <td>{statistics.pstdev(seconds)*1000:.2f}</td><td>{r['max_abs']:.2e}</td>
            <td>{r['effect_error']:.2e}</td><td><details><summary>表示</summary>{points}</details></td></tr>""")
    opt = first["options"]
    return f"""<!doctype html><html lang="ja"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>CaCE 推論性能</title><style>
    body{{font:15px system-ui;color:#152b40;background:#f5f8fa;margin:4vw}}
    table{{background:white;width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
    th,td{{padding:12px;text-align:right;border-bottom:1px solid #d6e0ea;white-space:nowrap}}
    th{{background:#18394c;color:white}}.bar{{min-width:155px;padding:5px;
    background:linear-gradient(to right,#9ce5d1 var(--w),#eef5f6 var(--w))}}
    summary{{cursor:pointer;color:#006659}}details{{white-space:normal;max-width:180px}}
    </style><h1>CaCE 推論性能</h1><p>{escape(str(opt['dataset']))} / {escape(str(opt['model']))}
    · {int(first['images']):,} 枚 · 準備 {int(opt['warmup'])} 回 · 測定 {int(opt['repeat'])} 回</p>
    <p>{'<br>'.join(notes)}</p><div style="overflow:auto"><table><thead><tr>
    <th>バッチ</th><th>条件</th><th>枚/秒</th><th>倍率</th><th>ピーク MiB</th>
    <th>中央値 ms</th><th>標準偏差 ms</th><th>最大確率差</th><th>CaCE差</th><th>各試行 ms</th>
    </tr></thead><tbody>{''.join(rows)}</tbody></table></div>
    <p>倍率は同じバッチの候補速度÷基準速度。各誤差は各環境内で先頭{int(first['checked_pairs'])}対を逐次版と照合した値。</p></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--batches", nargs="+", type=int, help="select matching batch sizes")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        html = render(args.baseline, args.candidate, args.batches)
        with args.output.open("x", encoding="utf8") as output:
            output.write(html)
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
