"""Construct disjoint, deterministic token panels without invoking a model."""

import hashlib
import re
from collections import Counter
from pathlib import Path

import numpy as np

from metrology.fetch import corpus
from scripts.verify import fixtures

SEEDS = {"calibration": 260032100, "confirmation": 260032200}
BINS = {"short": (96, 255), "medium": (256, 383), "long": (384, 511), "prefix": (512, None)}
QUOTAS = {"calibration": (2, 2, 2, 6), "confirmation": (4, 6, 6, 32)}
LENGTHS = (1, 2, 8, 31, 127, 255, 511, 512)
TOKENIZER = "dfff07d929db979913f166ec94a6f5ecad4c70cfed8eb5c9cbe7e464455e46f5"


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def old_inputs():
    """All four 001A splits, supplementary phase and 001B challenges."""
    fixed = [
        ids
        for split in ("pilots", "boundary", "confirmation", "replication")
        for ids in fixtures(split).values()
    ]
    vocab = np.unique(sum(fixed[:8], []))
    for seed, n in ((260032003, 16), (2026121401, 32)):
        g = rng(seed)
        fixed.extend(g.integers(512, size=512).tolist() for _ in range(n))
    g = rng(2026121402)
    fixed.extend([1] + g.choice(vocab, 511).tolist() for _ in range(4))
    fixed.extend(np.resize(g.integers(512, size=m), 512).tolist() for m in (3, 5, 7, 13))
    fixed.extend([i] * 512 for i in [0, 1, 256, 346])
    fixed.extend(g.choice(512, size=2, replace=False).tolist() * 256 for _ in range(4))
    return fixed, vocab


def shingles(seq, k):
    return set(zip(*(seq[i:] for i in range(k))))


def family(doc, tokens):
    # Compare both complete documents and the actual measured token window.
    # Mask name variation, then case-fold and discard punctuation for this screen only.
    words = re.findall(r"[A-Za-z]+", doc)
    masked = tuple("*" if w.istitle() else w.lower() for w in words)
    return (shingles(masked, 4), shingles(tokens[:512], 10))


def related(a, b):
    for x, y in zip(a, b, strict=True):
        small = min(len(x), len(y))
        if small and 2 * len(x & y) >= small:
            return True
    return False


def near(ids, others):
    """Same-length Hamming screen, plus shared long prefixes with pilot arrays."""
    for prior in others:
        if len(prior) == len(ids):
            limit = len(ids) // 10
            for x, y in zip(ids, prior, strict=True):
                limit -= x != y
                if limit < 0:
                    break
            if limit >= 0:
                return True
        if min(len(prior), len(ids)) >= 16 and ids[:16] == prior[:16]:
            return True
    return False


def records(stop):
    raw = corpus()
    marker = b"<|endoftext|>"
    start = 0
    docs = []
    for _ in range(stop):
        end = raw.index(marker, start)
        docs.append(raw[start:end].decode("utf8").strip())
        start = end + len(marker)
    return docs


def processor():
    import sentencepiece as spm

    model = Path("data/tok512.model").read_bytes()
    if sha(model) != TOKENIZER or spm.__version__ != "0.2.3":
        raise ValueError("tokenizer bytes or SentencePiece version")
    sp = spm.SentencePieceProcessor(model_proto=model)
    if (sp.vocab_size(), sp.bos_id(), sp.eos_id(), sp.unk_id()) != (512, 1, 2, 0):
        raise ValueError("tokenizer vocabulary")
    return sp


def story_panel(split, sp, docs, families, prior, cases):
    seed = SEEDS[split]
    offsets = rng(seed).permutation(5000) + (0 if split == "calibration" else 5000)
    slots = dict(zip(BINS, QUOTAS[split], strict=True))
    counts = Counter()
    for row in map(int, offsets):
        if not any(slots.values()):
            break
        doc = docs[row]
        ids = [1] + sp.encode(doc, out_type=int, enable_sampling=False)
        group = next(
            (
                k
                for k, (lo, hi) in BINS.items()
                if lo <= len(ids) and (hi is None or len(ids) <= hi)
            ),
            None,
        )
        if not group or not slots[group] or 0 in ids:
            counts["ineligible_or_full"] += 1
            continue
        sig = family(doc, ids)
        if any(related(sig, p) for p in families) or near(ids[:512], prior):
            counts["duplicate_family"] += 1
            continue
        idx = QUOTAS[split][list(BINS).index(group)] - slots[group]
        label = f"{group}-{idx:02d}"
        base = ids[:512]
        treatments = {
            "story": base,
            "shuffle": [1] + rng([seed, row, 1]).permutation(base[1:]).tolist(),
            "uniform": [1] + rng([seed, row, 2]).integers(512, size=len(base) - 1).tolist(),
        }
        # Reject the complete triplet on a collision. Do not retry individual shuffles.
        checked = []
        for seq in treatments.values():
            if near(seq, prior + checked):
                break
            checked.append(seq)
        if len(checked) != 3:
            counts["control_collision"] += 1
            continue
        for arm, seq in treatments.items():
            cases.append(
                dict(
                    key=f"{label}-{arm}",
                    family=label,
                    arm=arm,
                    tokens=seq,
                    record=row,
                    text_sha256=sha(doc.encode()),
                    original_length=len(ids),
                )
            )
        slots[group] -= 1
        prior.extend(checked)
        families.append(sig)
    if any(slots.values()):
        raise ValueError(f"incomplete story strata {slots}")
    return dict(counts)


def panel(split):
    if split not in SEEDS:
        raise ValueError("unknown split")
    sp = processor()
    docs = records(5000 if split == "calibration" else 10000)
    prior, vocab = old_inputs()
    families = []
    for stage in SEEDS:
        cases = []
        exclusions = story_panel(stage, sp, docs, families, prior, cases)
        seed = SEEDS[stage]
        for n in LENGTHS:
            g = rng([seed, 10, n])
            # First eligible draw, capped and recorded. Mainly relevant at n=1.
            for attempt in range(100):
                ids = g.integers(512, size=n).tolist()
                if not near(ids, prior):
                    break
            else:
                raise ValueError("boundary collision")
            prior.append(ids)
            cases.append(dict(key=f"boundary-{n}", arm="boundary", tokens=ids, attempt=attempt))
        for i in range(3 if stage == "calibration" else 8):
            ids = [1] + rng([seed, 11, i]).choice(vocab, size=511).tolist()
            if near(ids, prior):
                raise ValueError("sensitivity collision")
            prior.append(ids)
            cases.append(dict(key=f"sensitive-{i}", arm="sensitive", tokens=ids))
        for name, ids in (
            ("constant", [117 if stage == "calibration" else 231] * 512),
            ("alternating", ([47, 499] if stage == "calibration" else [25, 445]) * 256),
        ):
            if near(ids, prior):
                raise ValueError("pattern collision")
            prior.append(ids)
            cases.append(dict(key=name, arm="pattern", tokens=ids))
        if stage == split:
            return cases, exclusions
