#!/usr/bin/env python3
"""Mine affix/rarity stats and write an AffixDP tokenizer on frozen NPMI vocab."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from affix_dp.mine import build_word_freqs, mine_affix_bundle
DEFAULT_LANGS = ["en", "hi", "mr", "ta", "te", "kn"]

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable=None, **kwargs):  # type: ignore[misc]
        return iterable if iterable is not None else range(0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train AffixDP (encode weights on frozen NPMI)")
    p.add_argument("--npmi-dir", type=Path, default=ROOT / "npmi_beta_sweep" / "b1.2")
    p.add_argument("--corpus-dir", type=Path, default=ROOT / "data" / "corpus")
    p.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    p.add_argument("--lambda-a", type=float, default=0.25)
    p.add_argument("--lambda-r", type=float, default=0.1)
    p.add_argument("--f-min", type=int, default=50, help="Min affix hit mass")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Default: artifacts/affixdp/b{beta}",
    )
    return p.parse_args()


def iter_train_lines(corpus_dir: Path, langs: list[str]):
    for lang in langs:
        path = corpus_dir / f"{lang}.train.txt"
        if not path.exists():
            print(f"Skip missing {path}", file=sys.stderr)
            continue
        with path.open(encoding="utf-8", errors="replace") as f:
            yield from f


def main() -> int:
    args = parse_args()
    src = args.npmi_dir / "tokenizer.json"
    if not src.exists():
        print(f"Missing {src}", file=sys.stderr)
        return 1
    if not args.corpus_dir.is_dir():
        print(f"Missing corpus: {args.corpus_dir}", file=sys.stderr)
        return 1

    state = json.loads(src.read_text(encoding="utf-8"))
    token_to_id = {k: int(v) for k, v in state["token_to_id"].items()}
    beta = float(state.get("beta", 1.2))
    out_dir = args.out_dir or (ROOT / "artifacts" / "affixdp" / f"b{beta:g}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Source vocab: {src}  ({len(token_to_id)} tokens)")
    print(f"lambda_a={args.lambda_a}  lambda_r={args.lambda_r}  f_min={args.f_min}")
    print(f"Out: {out_dir}")

    print("Building word dictionary…")
    freqs = build_word_freqs(
        tqdm(iter_train_lines(args.corpus_dir, args.langs), desc="words")
    )
    word_freqs = [(w, f) for w, f in freqs.items() if w and f > 0]
    print(f"Word types: {len(word_freqs):,}")

    print("Mining affix scores + rarity…")
    affix_scores, rarity = mine_affix_bundle(
        word_freqs, token_to_id, f_min=args.f_min
    )
    n_pos = sum(1 for v in affix_scores.values() if v > 0)
    print(f"Affix pieces with score>0: {n_pos:,} / {len(affix_scores):,}")

    out_state = {
        "version": "0.1",
        "algorithm": "affixdp",
        "beta": beta,
        "lambda_a": args.lambda_a,
        "lambda_r": args.lambda_r,
        "f_min": args.f_min,
        "vocab_size": len(token_to_id),
        "special_tokens": list(
            state.get("special_tokens") or ["<pad>", "<unk>", "<bos>", "<eos>"]
        ),
        "merges": state.get("merges", []),
        "token_to_id": token_to_id,
        "affix_scores": affix_scores,
        "rarity": rarity,
        "source_tokenizer": str(src),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "languages": args.langs,
        "corpus_dir": str(args.corpus_dir),
    }
    tok_path = out_dir / "tokenizer.json"
    tok_path.write_text(
        json.dumps(out_state, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    scores_path = out_dir / "affix_scores.json"
    scores_path.write_text(
        json.dumps(
            {
                "affix_scores": affix_scores,
                "rarity": rarity,
                "lambda_a": args.lambda_a,
                "lambda_r": args.lambda_r,
                "f_min": args.f_min,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    report = {
        "algorithm": "affixdp",
        "beta": beta,
        "lambda_a": args.lambda_a,
        "lambda_r": args.lambda_r,
        "f_min": args.f_min,
        "vocab_size": len(token_to_id),
        "n_word_types": len(word_freqs),
        "n_affix_nonzero": n_pos,
        "source_tokenizer": str(src),
        "tokenizer_path": str(tok_path),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    report_path = out_dir / "report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {tok_path}")
    print(f"Wrote {scores_path}")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
