"""Corpus-only affix / rarity statistics for AffixDP (no UD at train time)."""

from __future__ import annotations

import math
import unicodedata
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")
WordFreq = Tuple[str, int]


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def build_word_freqs(lines: Iterable[str]) -> Dict[str, int]:
    freqs: Dict[str, int] = defaultdict(int)
    for line in lines:
        line = line.rstrip("\n\r")
        if not line:
            continue
        for word in nfc(line).split():
            if word:
                freqs[word] += 1
    return dict(freqs)


def piece_vocab(token_to_id: Dict[str, int]) -> List[str]:
    return [t for t in token_to_id if t and t not in SPECIAL_TOKENS]


def mine_affix_scores(
    word_freqs: Sequence[WordFreq],
    pieces: Sequence[str],
    *,
    f_min: int = 50,
) -> Dict[str, float]:
    """
    AffixScore(t) = max(suffix_rate, prefix_rate) in [0, 1].

    Rates use freq-weighted mass of words that end/start with t as a proper
    affix, divided by mass of words long enough to host t (|w| > |t|).
    Requires total hit mass ≥ f_min.
    """
    piece_set = [t for t in pieces if t and t not in SPECIAL_TOKENS]
    if not piece_set:
        return {}

    piece_lookup = set(piece_set)
    max_len = max(len(t) for t in piece_set)

    mass_by_len: Dict[int, float] = defaultdict(float)
    for word, freq in word_freqs:
        if word and freq > 0:
            mass_by_len[len(word)] += float(freq)

    def mass_longer_than(L: int) -> float:
        return sum(m for k, m in mass_by_len.items() if k > L)

    longer_cache: Dict[int, float] = {}
    suffix_denom: Dict[str, float] = {}
    prefix_denom: Dict[str, float] = {}
    for t in piece_set:
        L = len(t)
        if L not in longer_cache:
            longer_cache[L] = mass_longer_than(L)
        suffix_denom[t] = longer_cache[L]
        prefix_denom[t] = longer_cache[L]

    suffix_hits: Dict[str, float] = defaultdict(float)
    prefix_hits: Dict[str, float] = defaultdict(float)
    for word, freq in word_freqs:
        if not word or freq <= 0:
            continue
        n = len(word)
        f = float(freq)
        for L in range(1, min(n, max_len + 1)):
            if L >= n:
                break
            suf = word[n - L :]
            if suf in piece_lookup:
                suffix_hits[suf] += f
            pre = word[:L]
            if pre in piece_lookup:
                prefix_hits[pre] += f

    scores: Dict[str, float] = {}
    for t in piece_set:
        sh = suffix_hits.get(t, 0.0)
        ph = prefix_hits.get(t, 0.0)
        if sh + ph < float(f_min):
            scores[t] = 0.0
            continue
        sd = suffix_denom.get(t, 0.0)
        pd = prefix_denom.get(t, 0.0)
        s_rate = (sh / sd) if sd > 0 else 0.0
        p_rate = (ph / pd) if pd > 0 else 0.0
        scores[t] = max(0.0, min(1.0, max(s_rate, p_rate)))
    return scores


def mine_rarity(
    word_freqs: Sequence[WordFreq],
    pieces: Sequence[str],
) -> Dict[str, float]:
    """
    rarity(t) = 1 / (1 + log(1 + count(t))) where count is substring
    occurrence mass of surface t in training word types.
    """
    piece_set = [t for t in pieces if t and t not in SPECIAL_TOKENS]
    counts: Dict[str, float] = {t: 0.0 for t in piece_set}
    lookup = set(piece_set)
    max_len = max((len(t) for t in piece_set), default=1)

    for word, freq in word_freqs:
        if not word or freq <= 0:
            continue
        n = len(word)
        f = float(freq)
        for i in range(n):
            for j in range(i + 1, min(n, i + max_len) + 1):
                sub = word[i:j]
                if sub in lookup:
                    counts[sub] += f

    return {
        t: 1.0 / (1.0 + math.log(1.0 + counts.get(t, 0.0)))
        for t in piece_set
    }


def mine_affix_bundle(
    word_freqs: Sequence[WordFreq],
    token_to_id: Dict[str, int],
    *,
    f_min: int = 50,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    pieces = piece_vocab(token_to_id)
    return mine_affix_scores(word_freqs, pieces, f_min=f_min), mine_rarity(word_freqs, pieces)
