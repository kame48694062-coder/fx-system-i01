"""T2: fx-strategy-data の mt5/ から H1・H4・D1 のParquetと欠落一覧を作る。

使い方:
    python -m fxsys.data.ingest --src ../fx-strategy-data/mt5

出力（config の data.processed_dir）:
    {SYMBOL}_{H1,H4,D1}.parquet / gaps.csv / manifest.json / docs/data_gaps.md
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd

from fxsys.config import ROOT, load_config
from fxsys.data.bars import GAP_COLUMNS, GAP_UNKNOWN, find_gaps, prepare_h1, read_h1_csv, resample_server, validate_h1


def load_bars(symbol: str, timeframe: str, processed_dir: str | Path | None = None) -> pd.DataFrame:
    """整備済みの足を読む（後続タスクの入口）。"""
    if processed_dir is None:
        processed_dir = ROOT / load_config()["data"]["processed_dir"]
    return pd.read_parquet(Path(processed_dir) / f"{symbol}_{timeframe}.parquet")


def _source_commit(src: Path) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return r.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _known_until(src: Path) -> pd.Timestamp | None:
    meta = src / "meta.json"
    if not meta.is_file():
        return None
    exported = json.loads(meta.read_text(encoding="utf-8")).get("exported_at_utc")
    return pd.Timestamp(exported).tz_convert("UTC") if exported else None


def run(src: str | Path, out_dir: str | Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """取り込みを実行し、manifest（件数・期間・欠落数）を返す。"""
    src, out_dir = Path(src), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_cfg = cfg["data"]
    known_until = _known_until(src)

    h1_by_symbol = {}
    for symbol in data_cfg["symbols"]:
        raw = read_h1_csv(src / f"{symbol}_H1.csv")
        validate_h1(raw, symbol)
        h1_by_symbol[symbol] = prepare_h1(raw, data_cfg["start"], known_until)
    end = max(h1["time"].iloc[-1] for h1 in h1_by_symbol.values())

    manifest: dict[str, Any] = {
        "source_repo": cfg["data_source"]["repo"],
        "source_dir": cfg["data_source"]["dir"],
        "source_commit": _source_commit(src),
        "exported_at_utc": known_until.isoformat() if known_until is not None else None,
        "files": {},
    }
    gaps = []
    for symbol, h1 in h1_by_symbol.items():
        g = find_gaps(h1, symbol, data_cfg["session"], data_cfg["holidays"], end=end)
        gaps.append(g)
        for tf, hours in data_cfg["timeframes"].items():
            bars = resample_server(h1, hours)
            name = f"{symbol}_{tf}.parquet"
            bars.to_parquet(out_dir / name, index=False)
            manifest["files"][name] = {
                "rows": len(bars),
                "first": bars["time"].iloc[0].isoformat(),
                "last": bars["time"].iloc[-1].isoformat(),
            }
        manifest.setdefault("gaps", {})[symbol] = {
            "ranges": len(g),
            "missing_h1": int(g["missing_h1"].sum()),
            "unknown_ranges": int((g["kind"] == GAP_UNKNOWN).sum()),
        }
    gaps_df = pd.concat(gaps, ignore_index=True) if gaps else pd.DataFrame(columns=GAP_COLUMNS)
    gaps_df.to_csv(out_dir / "gaps.csv", index=False)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def write_gap_report(out_dir: str | Path, path: str | Path) -> None:
    """gaps.csv と manifest.json から、人が読む欠落一覧（Markdown）を書く。"""
    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    gaps = pd.read_csv(out_dir / "gaps.csv")
    lines = [
        "# 足データの欠落一覧（T2）",
        "",
        "`python -m fxsys.data.ingest` が作る。手で書き換えない。",
        "",
        f"- 元データ: {manifest['source_repo']} の {manifest['source_dir']}/（commit {manifest['source_commit']}、書き出し {manifest['exported_at_utc']}）",
        "- 欠落の定義: 週の取引時間（config の data.session）の中でH1が無い時刻。補完はしていない",
        "- 分類: 年末年始・クリスマスの日付に重なるものは「休場」、それ以外は「要確認」",
        "- 米国と欧州の夏時間がずれる週は、週明けがサーバー時間の日曜23時になり、H4・D1にH1が1本だけの足ができる（MT5と同じ）。本数は n_h1 列で分かる",
        "- ペアの末尾が他より短いときは、その分も欠落として出す",
        "",
        "## 作成した足",
        "",
        "| ファイル | 本数 | 最初（UTC） | 最後（UTC） |",
        "|---|---|---|---|",
    ]
    for name, f in manifest["files"].items():
        lines.append(f"| {name} | {f['rows']} | {f['first'][:16]} | {f['last'][:16]} |")
    lines += ["", "## 欠落の件数", "", "| ペア | 区間数 | 欠けたH1の本数 | うち要確認の区間 |", "|---|---|---|---|"]
    for symbol, g in manifest["gaps"].items():
        lines.append(f"| {symbol} | {g['ranges']} | {g['missing_h1']} | {g['unknown_ranges']} |")
    lines += ["", "## 欠落の区間", "", "| ペア | 開始（UTC） | 終了（UTC） | 開始（サーバー時間） | 欠けたH1 | 分類 |", "|---|---|---|---|---|---|"]
    for r in gaps.itertuples():
        lines.append(f"| {r.symbol} | {r.start_utc[:16]} | {r.end_utc[:16]} | {r.start_server[:16]} | {r.missing_h1} | {r.kind} |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", required=True, help="fx-strategy-data の mt5/ へのパス")
    p.add_argument("--out", default=str(ROOT / cfg["data"]["processed_dir"]))
    p.add_argument("--report", default=str(ROOT / "docs" / "data_gaps.md"))
    args = p.parse_args()
    manifest = run(args.src, args.out, cfg)
    write_gap_report(args.out, args.report)
    print(json.dumps(manifest["gaps"], ensure_ascii=False))


if __name__ == "__main__":
    main()
