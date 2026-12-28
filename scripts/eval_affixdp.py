#!/usr/bin/env python3
"""Evaluate AffixDP vs matched BPE/Unigram on efficiency, info, morph."""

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
from tokengraph.conllu import find_conllu_files, load_conllu_files
from tokengraph.info_metrics import evaluate_information
from tokengraph.morph_eval import evaluate_morphology
DEFAULT_LANGS = ["en", "hi", "mr", "ta", "te", "kn"]

UD_LANGS = ["en", "hi", "mr", "ta", "te"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Eval AffixDP vs baselines")
    p.add_argument("--beta", type=float, default=1.2)
    p.add_argument("--affixdp-dir", type=Path, default=None)
    p.add_argument(
        "--baselines-dir",
        type=Path,
        default=ROOT / "artifacts" / "baselines" / "10176",
    )
    p.add_argument("--corpus-dir", type=Path, default=ROOT / "data" / "corpus")
    p.add_argument("--ud-dir", type=Path, default=ROOT / "data" / "ud")
    p.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    p.add_argument("--skip-morph", action="store_true")
    p.add_argument("--out-dir", type=Path, default=None)
    return p.parse_args()


class _Adapter:
    def __init__(self, encode_fn, unk_id: int = 1):
        self._encode = encode_fn
        self.unk_id = unk_id

    def encode(self, text: str) -> list[int]:
        return self._encode(text)

    def decode(self, ids) -> str:
        return ""


def try_hf(path: Path):
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    if not path.exists():
        return None
    return Tokenizer.from_file(str(path))


def load_ud(ud_dir: Path, lang: str):
    man = ud_dir / "manifest.json"
    if man.exists():
        data = json.loads(man.read_text(encoding="utf-8"))
        entry = data.get("languages", {}).get(lang)
        if entry and "path" in entry:
            return load_conllu_files(
                find_conllu_files(Path(entry["path"]), official_only=True)
            )
    return load_conllu_files(find_conllu_files(ud_dir / lang, official_only=True))


def eval_efficiency(name: str, tokenizer, corpus_dir: Path, langs: list[str]) -> dict[str, Any]:
    per = {}
    for lang in langs:
        path = corpus_dir / f"{lang}.valid.txt"
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        per[lang] = evaluate_lines(
            tokenizer, tqdm(lines, desc=f"eff/{name}/{lang}", leave=False)
        )
    summary = summarize_metrics(per)
    macro = summary.get("macro", summary)
    return {"per_language": per, "macro": macro}


def eval_info(name: str, encode: Callable, corpus_dir: Path, langs: list[str], vocab_size: int):
    per = {}
    for lang in langs:
        path = corpus_dir / f"{lang}.valid.txt"
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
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


def eval_morph(name: str, encode, surface_fn, ud_dir: Path, langs: list[str]):
    per = {}
    for lang in langs:
        if lang == "kn" or lang not in UD_LANGS:
            if lang == "kn":
                per[lang] = {"status": "unavailable"}
            continue
        sents = load_ud(ud_dir, lang)
        if not sents:
            per[lang] = {"status": "missing_data"}
            continue
        m = evaluate_morphology(sents, encode, surface_fn)
        m["status"] = "ok"
        if m.get("n_gold_cuts", 0) == 0:
            m["exclude_from_macro"] = True
        per[lang] = m
    usable = [
        m for m in per.values() if m.get("status") == "ok" and not m.get("exclude_from_macro")
    ]
    macro = {}
    if usable:
        for k in ("mba_f1", "mba_recall", "mba_precision"):
            macro[k] = sum(m[k] for m in usable) / len(usable)
        macro["n_langs"] = len(usable)
    return {"per_language": per, "macro": macro}


def judge_targets(sys_block: dict, bpe: dict, uni: dict) -> dict[str, Any]:
    ef = sys_block.get("efficiency", {}).get("macro", {}).get("fertility")
    bf = bpe.get("efficiency", {}).get("macro", {}).get("fertility")
    uf = uni.get("efficiency", {}).get("macro", {}).get("fertility")
    em = sys_block.get("morph", {}).get("macro", {}).get("mba_f1")
    bm = bpe.get("morph", {}).get("macro", {}).get("mba_f1")
    um = uni.get("morph", {}).get("macro", {}).get("mba_f1")
    eb = sys_block.get("information", {}).get("macro", {}).get("unigram_bpc")
    bb = bpe.get("information", {}).get("macro", {}).get("unigram_bpc")

    morph_ok = (
        em is not None and bm is not None and um is not None and em > bm and em >= um
    )
    fert_ok = ef is not None and bf is not None and ef <= 1.05 * bf
    fert_stretch = ef is not None and uf is not None and ef <= uf
    bpc_ok = eb is not None and bb is not None and eb <= bb

    return {
        "mba_beats_bpe_and_ge_unigram": morph_ok,
        "fertility_within_1_05_bpe": fert_ok,
        "fertility_le_unigram_stretch": fert_stretch,
        "bpc_le_bpe": bpc_ok,
        "pass_must": bool(morph_ok and fert_ok),
        "values": {
            "affixdp_fertility": ef,
            "bpe_fertility": bf,
            "unigram_fertility": uf,
            "affixdp_mba_f1": em,
            "bpe_mba_f1": bm,
            "unigram_mba_f1": um,
            "affixdp_bpc": eb,
            "bpe_bpc": bb,
        },
    }


def main() -> int:
    args = parse_args()
    affix_dir = args.affixdp_dir or (ROOT / "artifacts" / "affixdp" / f"b{args.beta:g}")
    tok_path = affix_dir / "tokenizer.json"
    if not tok_path.exists():
        print(f"Missing {tok_path}; run train_affixdp / download Kaggle zip", file=sys.stderr)
        return 1

    print(f"Loading AffixDP from {tok_path}")
    tok = AffixDPTokenizer.load(tok_path)
    systems: dict[str, Any] = {}

    print("=== affixdp ===")
    adapter = _Adapter(tok.encode, tok.unk_id)
    block: dict[str, Any] = {
        "vocab_size": len(tok.vocab),
        "beta": args.beta,
        "lambda_a": tok.lambda_a,
        "lambda_r": tok.lambda_r,
        "encode_variant": "affixdp",
        "efficiency": eval_efficiency("affixdp", adapter, args.corpus_dir, args.langs),
        "information": eval_info(
            "affixdp", tok.encode, args.corpus_dir, args.langs, len(tok.vocab)
        ),
    }
    if not args.skip_morph:
        block["morph"] = eval_morph(
            "affixdp",
            tok.encode,
            lambda tid: tok.inverse_vocab.get(int(tid), ""),
            args.ud_dir,
            args.langs,
        )
    systems["affixdp"] = block

    for kind in ("bpe", "unigram"):
        path = args.baselines_dir / f"{kind}.json"
        hf = try_hf(path)
        if hf is None:
            print(f"Skip {kind}: missing {path}")
            continue
        print(f"=== {kind} ===")

        def _enc(text: str, _t=hf) -> list[int]:
            return _t.encode(unicodedata.normalize("NFC", text)).ids

        hf_adapter = _Adapter(_enc, hf.token_to_id("<unk>") or 1)
        surf = lambda tid, _t=hf: _t.id_to_token(int(tid)) or ""
        systems[kind] = {
            "vocab_size": hf.get_vocab_size(),
            "path": str(path),
            "efficiency": eval_efficiency(kind, hf_adapter, args.corpus_dir, args.langs),
            "information": eval_info(
                kind, _enc, args.corpus_dir, args.langs, hf.get_vocab_size()
            ),
        }
        if not args.skip_morph:
            systems[kind]["morph"] = eval_morph(kind, _enc, surf, args.ud_dir, args.langs)

    targets = {}
    if "bpe" in systems and "unigram" in systems:
        targets = judge_targets(systems["affixdp"], systems["bpe"], systems["unigram"])

    out_dir = args.out_dir or (ROOT / "artifacts" / "affixdp" / f"b{args.beta:g}")
    out_dir.mkdir(parents=True, exist_ok=True)

    out = {
        "version": "0.1",
        "track": "affixdp",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "beta": args.beta,
        "affixdp_dir": str(affix_dir),
        "baselines_dir": str(args.baselines_dir),
        "systems": systems,
        "affixdp": systems.get("affixdp"),
        "targets_result": targets,
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        f"# AffixDP beta={args.beta} summary",
        "",
        "| System | Fertility | BPC | MBA F1 |",
        "|--------|----------:|----:|-------:|",
    ]

    def _fmt(x: Any) -> str:
        if x is None or (isinstance(x, float) and x != x):
            return "n/a"
        try:
            return f"{float(x):.4f}"
        except (TypeError, ValueError):
            return "n/a"

    for name, blk in systems.items():
        fert = blk.get("efficiency", {}).get("macro", {}).get("fertility")
        bpc = blk.get("information", {}).get("macro", {}).get("unigram_bpc")
        mba = blk.get("morph", {}).get("macro", {}).get("mba_f1")
        lines.append(f"| {name} | {_fmt(fert)} | {_fmt(bpc)} | {_fmt(mba)} |")
    lines.append("")
    if targets:
        lines.append(f"**pass_must** = `{targets.get('pass_must')}`")
        lines.append("")
        lines.append(f"Targets detail: `{json.dumps(targets)}`")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote {metrics_path}")
    if targets:
        print(f"pass_must={targets.get('pass_must')} details={targets}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
