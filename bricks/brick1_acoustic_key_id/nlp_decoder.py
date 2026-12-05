from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from core.schemas import TextDomain

CANONICAL_37_VOCAB: Tuple[str, ...] = (
    *[chr(c) for c in range(ord("a"), ord("z") + 1)],
    *[str(d) for d in range(10)],
    "space",
)

COMMAND_GRAMMAR_WORDS: Tuple[str, ...] = (
    "walk",
    "stop",
    "left",
    "right",
    "back",
    "forage",
    "groom",
    "freeze",
)

PROSE_MINI_LEXICON: Tuple[str, ...] = (
    "the",
    "and",
    "walk",
    "stop",
    "left",
    "right",
    "back",
    "forage",
    "groom",
    "freeze",
    "chimera",
    "fly",
    "sensor",
    "test",
    "hello",
    "world",
)

_QWERTY_ROWS = [
    "1234567890",
    "qwertyuiop",
    "asdfghjkl",
    "zxcvbnm",
]

_KEY_COORDS: Dict[str, Tuple[float, float]] = {}
for _r_idx, _row in enumerate(_QWERTY_ROWS):
    _offset = 0.25 * _r_idx if _r_idx > 0 else 0.0
    for _c_idx, _ch in enumerate(_row):
        _KEY_COORDS[_ch] = (float(_r_idx), float(_c_idx) + _offset)
_KEY_COORDS["space"] = (4.0, 4.5)


def qwerty_distance(key_a: str, key_b: str) -> float:
    """Euclidean physical key distance on QWERTY layout (normalized)."""
    if key_a == key_b:
        return 0.0
    ca = _KEY_COORDS.get(key_a)
    cb = _KEY_COORDS.get(key_b)
    if ca is None or cb is None:
        return 3.0
    return math.hypot(ca[0] - cb[0], ca[1] - cb[1])


@dataclass(frozen=True)
class BeamDecodeResult:
    domain: TextDomain
    streams: Dict[str, str]
    selected_text: str
    nlp_bypassed: bool


def _token_to_char(tok: str) -> str:
    return " " if tok == "space" else tok


def _score_word_against_probs(
    word: str,
    prob_seq: Sequence[np.ndarray],
    vocab: Sequence[str],
    temperature: float,
    in_lexicon: bool = True,
    qwerty_penalty: float = 0.6,
    lm_weight: float = 2.0,
) -> float:
    vocab_idx = {k: i for i, k in enumerate(vocab)}
    raw_tokens = [vocab[int(np.argmax(p))] for p in prob_seq]
    inv_t = 1.0 / max(temperature, 1e-3)
    score = lm_weight if in_lexicon else -lm_weight
    for ch, p_vec, raw_tok in zip(word, prob_seq, raw_tokens):
        tok = "space" if ch == " " else ch
        idx = vocab_idx.get(tok)
        if idx is None:
            return -1e9
        p = max(float(p_vec[idx]), 1e-9)
        score += inv_t * math.log(p) - qwerty_penalty * qwerty_distance(tok, raw_tok)
    return score


def decode_qwerty_streams(
    prob_sequence: Sequence[np.ndarray],
    domain: TextDomain,
    vocab: Sequence[str] = CANONICAL_37_VOCAB,
    temperatures: Sequence[float] = (0.0, 0.2, 0.7, 1.2),
) -> BeamDecodeResult:
    """Decode full 37-way probability vectors deterministically without Top-p sampling.

    Stream 0 (T=0.0) is strictly preserved and selected when domain is PASSWORD_OR_CODE.
    """
    if not prob_sequence:
        return BeamDecodeResult(domain=domain, streams={"T=0.0": ""}, selected_text="", nlp_bypassed=True)

    probs = [np.asarray(p, dtype=np.float64) for p in prob_sequence]
    raw_tokens = [vocab[int(np.argmax(p))] for p in probs]
    raw_text = "".join(_token_to_char(t) for t in raw_tokens)
    streams: Dict[str, str] = {"T=0.0": raw_text}

    if domain == TextDomain.PASSWORD_OR_CODE or domain == TextDomain.AMBIENT_NOISE:
        return BeamDecodeResult(
            domain=domain,
            streams=streams,
            selected_text=raw_text,
            nlp_bypassed=True,
        )

    lexicon = COMMAND_GRAMMAR_WORDS if domain == TextDomain.ROBOT_COMMAND else PROSE_MINI_LEXICON
    candidates = [w for w in lexicon if len(w) == len(probs)]

    for temp in temperatures:
        if temp <= 0.0:
            continue
        label = f"T={temp:.1f}"
        if not candidates:
            streams[label] = raw_text
            continue
        best_word = raw_text
        best_score = _score_word_against_probs(
            raw_text, probs, vocab, temperature=temp, in_lexicon=(raw_text in lexicon)
        )
        for cand in candidates:
            sc = _score_word_against_probs(cand, probs, vocab, temperature=temp, in_lexicon=True)
            if sc > best_score:
                best_score = sc
                best_word = cand
        streams[label] = best_word

    preferred = streams.get("T=0.7", raw_text)
    if domain == TextDomain.ROBOT_COMMAND and preferred in COMMAND_GRAMMAR_WORDS:
        selected = preferred
    elif domain == TextDomain.ENGLISH_PROSE:
        selected = streams.get("T=0.2", raw_text)
    else:
        selected = raw_text

    return BeamDecodeResult(
        domain=domain,
        streams=streams,
        selected_text=selected,
        nlp_bypassed=False,
    )
