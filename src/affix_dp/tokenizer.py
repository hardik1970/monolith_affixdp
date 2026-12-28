"""AffixDP tokenizer — morphology-biased DP on a frozen NPMI vocabulary."""

from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Optional

SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")


def nfc_norm(text: str) -> str:
    return unicodedata.normalize("NFC", text)


class AffixDPTokenizer:
    """
    Encode with DP maximizing:

        score(piece, pos) = -1 + λ_a * AffixScore(piece) * boundary(pos)
                            - λ_r * rarity(piece)

    boundary is 1 only for word-initial prefixes or word-final suffixes.
    """

    def __init__(
        self,
        vocab: Dict[str, int],
        affix_scores: Dict[str, float],
        rarity: Dict[str, float],
        *,
        lambda_a: float = 0.25,
        lambda_r: float = 0.1,
        special_tokens: Optional[List[str]] = None,
        max_piece_len: int = 30,
    ) -> None:
        self.vocab = dict(vocab)
        self.inverse_vocab = {i: t for t, i in self.vocab.items()}
        self.affix_scores = {k: float(v) for k, v in affix_scores.items()}
        self.rarity = {k: float(v) for k, v in rarity.items()}
        self.lambda_a = float(lambda_a)
        self.lambda_r = float(lambda_r)
        self.special_tokens = list(special_tokens or SPECIAL_TOKENS)
        self.unk_id = self.vocab.get("<unk>", 1)
        self.pad_id = self.vocab.get("<pad>", 0)
        self.max_piece_len = max_piece_len
        # Pieces usable in segmentation (exclude specials)
        self._piece_set = {
            t for t in self.vocab if t and t not in SPECIAL_TOKENS
        }
        # Ensure alphabet chars are segmentable
        for t in list(self.vocab):
            if len(t) == 1:
                self._piece_set.add(t)

    def _edge_score(self, token: str, j: int, i: int, n: int) -> float:
        """Score for covering word[j:i] (length n word)."""
        is_prefix = j == 0
        is_suffix = i == n
        boundary = 1.0 if (is_prefix or is_suffix) else 0.0
        aff = self.affix_scores.get(token, 0.0)
        rare = self.rarity.get(token, 0.5)
        return -1.0 + self.lambda_a * aff * boundary - self.lambda_r * rare

    def _dp_word(self, word: str) -> List[str]:
        if not word:
            return []
        word = nfc_norm(word)
        n = len(word)
        dp = [(-math.inf, -1)] * (n + 1)
        dp[0] = (0.0, -1)
        max_len = min(self.max_piece_len, n)

        for i in range(1, n + 1):
            for token_len in range(1, min(i, max_len) + 1):
                j = i - token_len
                token = word[j:i]
                if token not in self._piece_set and token not in self.vocab:
                    continue
                if token not in self.vocab and len(token) != 1:
                    continue
                # Allow single chars even if somehow missing from piece_set
                if token not in self.vocab:
                    continue
                score = dp[j][0] + self._edge_score(token, j, i, n)
                if score > dp[i][0]:
                    dp[i] = (score, j)

            # Force one-char fallback if unreachable
            if dp[i][0] == -math.inf and i >= 1:
                ch = word[i - 1]
                prev = dp[i - 1][0]
                if prev > -math.inf:
                    dp[i] = (prev + self._edge_score(ch, i - 1, i, n), i - 1)

        if dp[n][0] == -math.inf:
            return list(word)

        segmentation: List[str] = []
        pos = n
        while pos > 0:
            prev_pos = dp[pos][1]
            if prev_pos < 0:
                segmentation.insert(0, word[:pos])
                break
            segmentation.insert(0, word[prev_pos:pos])
            pos = prev_pos
        return segmentation

    @classmethod
    def from_state(cls, state: dict) -> "AffixDPTokenizer":
        return cls(
            {k: int(v) for k, v in state["token_to_id"].items()},
            {k: float(v) for k, v in (state.get("affix_scores") or {}).items()},
            {k: float(v) for k, v in (state.get("rarity") or {}).items()},
            lambda_a=float(state.get("lambda_a", 0.25)),
            lambda_r=float(state.get("lambda_r", 0.1)),
            special_tokens=list(state.get("special_tokens") or SPECIAL_TOKENS),
        )

    @classmethod
    def load(cls, path: Path | str) -> "AffixDPTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_state(data)

    def encode(self, text: str) -> List[int]:
        text = nfc_norm(text)
        ids: List[int] = []
        for word in text.split():
            for piece in self._dp_word(word):
                ids.append(self.vocab.get(piece, self.unk_id))
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        parts: List[str] = []
        special = set(self.special_tokens)
        for tid in ids:
            tok = self.inverse_vocab.get(int(tid), "<unk>")
            if tok in special:
                continue
            parts.append(tok)
        return "".join(parts)

    def decode_words(self, text: str) -> str:
        text = nfc_norm(text)
        out_words: List[str] = []
        for word in text.split():
            ids = [self.vocab.get(p, self.unk_id) for p in self._dp_word(word)]
            out_words.append(self.decode(ids))
        return " ".join(out_words)

    def roundtrip_ok(self, text: str) -> bool:
        return self.decode_words(text) == " ".join(nfc_norm(text).split())
