#!/usr/bin/env python3
"""Evaluate AffixDP on FLORES-200 (fertility + BPC; no MBA)."""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable=None, **kwargs):  # type: ignore[misc]
        return iterable if iterable is not None else range(0)


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from affix_dp import AffixDPTokenizer
from tokengraph import evaluate_lines, summarize_metrics
from tokengraph.info_metrics import evaluate_information
DEFAULT_LANGS = ["en", "hi", "mr", "ta", "te", "kn"]


class _Adapter:
    def __init__(self, encode_fn: Callable[[str], list[int]], unk_id: int = 1):
        self._encode = encode_fn
        self.unk_id = unk_id

    def encode(self, text: str) -> list[int]:
        return self._encode(text)

    def decode(self, ids: list[int]) -> str:
        return ""


def try_hf(path: Path):
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    if not path.exists():
        return None
    return Tokenizer.from_file(str(path))


def load_flores_lines(flores_dir: Path, lang: str, split: str) -> list[str]:
    path = flores_dir / f"{lang}.{split}.txt"
    if not path.exists():
        return []
    return [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def run_efficiency(name, adapter, flores_dir, langs, split):
    per = {}
    for lang in langs:
        lines = load_flores_lines(flores_dir, lang, split)
        if not lines:
            continue
        per[lang] = evaluate_lines(
            adapter, tqdm(lines, desc=f"eff/{name}/{lang}", leave=False)
        )
    summary = summarize_metrics(per)
    return {"per_language": per, "macro": summary.get("macro", summary)}


def run_info(name, encode, flores_dir, langs, split, vocab_size):
    per = {}
    for lang in langs:
        lines = load_flores_lines(flores_dir, lang, split)
        if not lines:
            continue
        per[lang] = evaluate_information(
            encode,
            tqdm(lines, desc=f"info/{name}/{lang}", leave=False),
            vocab_size=vocab_size,
        )
    ok = list(per.values())
    macro = {}
    if ok:
        for k in ("unigram_entropy_bits", "normalized_entropy", "unigram_bpc"):
            macro[k] = sum(m[k] for m in ok) / len(ok)
    return {"per_language": per, "macro": macro}


def _fmt(x: Any) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "n/a"
    try:
        return f"{float(x):.4f}"
    except (TypeError, ValueError):
        return "n/a"


def parse_args():
    p = argparse.ArgumentParser(description="FLORES OOD eval for AffixDP")
    p.add_argument("--beta", type=float, default=1.2)
    p.add_argument("--affixdp-dir", type=Path, default=None)
    p.add_argument(
        "--baselines-dir",
        type=Path,
        default=ROOT / "artifacts" / "baselines" / "10176",
    )
    p.add_argument("--flores-dir", type=Path, default=ROOT / "data" / "flores200")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--split", choices=["dev", "devtest"], default="devtest")
    p.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    affix_dir = args.affixdp_dir or (ROOT / "artifacts" / "affixdp" / f"b{args.beta:g}")
    out_dir = args.out_dir or (
        ROOT / "artifacts" / "flores_eval_affixdp" / f"b{args.beta:g}"
    )
    tok_path = affix_dir / "tokenizer.json"
    if not tok_path.exists():
        print(f"Missing {tok_path}", file=sys.stderr)
        return 1
    if not args.flores_dir.exists():
        print(f"FLORES missing at {args.flores_dir}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AffixDPTokenizer.load(tok_path)
    systems: dict[str, Any] = {}

    print("=== affixdp ===")
    adapter = _Adapter(tok.encode, tok.unk_id)
    systems["affixdp"] = {
        "vocab_size": len(tok.vocab),
        "beta": args.beta,
        "efficiency": run_efficiency(
            "affixdp", adapter, args.flores_dir, args.langs, args.split
        ),
        "information": run_info(
            "affixdp",
            tok.encode,
            args.flores_dir,
            args.langs,
            args.split,
            len(tok.vocab),
        ),
    }

    for kind in ("bpe", "unigram"):
        path = args.baselines_dir / f"{kind}.json"
        hf = try_hf(path)
        if hf is None:
            continue
        print(f"=== {kind} ===")

        def _enc(text: str, _t=hf) -> list[int]:
            return _t.encode(unicodedata.normalize("NFC", text)).ids

        hf_adapter = _Adapter(_enc, hf.token_to_id("<unk>") or 1)
        systems[kind] = {
            "vocab_size": hf.get_vocab_size(),
            "efficiency": run_efficiency(
                kind, hf_adapter, args.flores_dir, args.langs, args.split
            ),
            "information": run_info(
                kind, _enc, args.flores_dir, args.langs, args.split, hf.get_vocab_size()
            ),
        }

    result = {
        "version": "0.1",
        "track": "flores_ood_eval_affixdp",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "beta": args.beta,
        "affixdp_dir": str(affix_dir),
        "systems": systems,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    lines = [
        f"# FLORES AffixDP (split={args.split})",
        "",
        "| System | Fertility | BPC |",
        "|--------|----------:|----:|",
    ]
    for name in ("affixdp", "bpe", "unigram"):
        if name not in systems:
            continue
        fert = systems[name].get("efficiency", {}).get("macro", {}).get("fertility")
        bpc = systems[name].get("information", {}).get("macro", {}).get("unigram_bpc")
        lines.append(f"| {name} | {_fmt(fert)} | {_fmt(bpc)} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
