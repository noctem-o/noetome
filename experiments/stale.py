"""B. Compare every suffix and stale control to a complete independent branch."""

import csv
import json
import signal
import sys
from pathlib import Path

import numpy as np

from experiments.replay import (
    MIX,
    VALUE,
    Session,
    counterfactual,
    last_only,
    predict_mix,
    suffix64,
)
from noetome.trace import numerical_digest
from reference import fp64
from scripts.verify import PILOTS, save


def error(x, y):
    return float(np.max(np.abs(x - y)))


def first_stale(full, bad):
    # In event order V precedes the rotated K snapshot. Recomputed pre-K and Q
    # are still fresh. A difference propagates to scores only after a stale write.
    differences = []
    from noetome.compare import timeline
    from noetome.trace import SITES

    for name, a in full.items():
        mask = a != bad[name]
        if mask.any():
            idx = np.unravel_index(mask.argmax(), mask.shape)
            differences.append((timeline(SITES.index(name), idx), name, list(map(int, idx))))
    if differences:
        _, site, index = min(differences)
        return [site, index]
    return None


def isolation(ids, session, spec):
    errors = []
    identity = session.digest()

    def invalid(what, other_ids, other_spec):
        try:
            session.audited(other_ids, other_spec)
        except ValueError as e:
            errors.append([what, str(e)])
        else:
            raise AssertionError(what)

    invalid("changed token", [0] + ids[1:], spec)
    invalid("different length", ids[:-1], spec)
    invalid("head as owner", ids, {**spec, "head": 0})
    invalid("wrong site", ids, {**spec, "site": MIX})
    old = session._snapshot
    session._snapshot = old[:-1] + bytes([old[-1] ^ 1])
    invalid("corrupt parent", ids, spec)
    session._snapshot = old
    session.engine.profile = "reverse"
    invalid("other arithmetic", ids, spec)
    session.engine.profile = "strict"
    original = session.audited(ids, spec)
    # Deliver SIGINT to this test process only, after C returns, before publication.
    try:
        session.audited(ids, spec, lambda: signal.raise_signal(signal.SIGINT))
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("missing interrupt")
    restored = session.audited(ids, spec)
    new = Session(ids)
    fresh = new.audited(ids, spec)
    if original != restored or fresh != original or identity != session.digest():
        raise AssertionError("failed restore")
    return {
        "rejections": errors,
        "interrupt": "SIGINT before publication",
        "restored": True,
        "fresh_session_equal": True,
        "identity": identity,
        "readout_only": True,
    }


def main(root):
    root.mkdir(parents=True, exist_ok=False)
    w = fp64.weights()
    observations = []
    controls = []
    fp32 = []
    for i, ids in enumerate(PILOTS):
        base = fp64.evaluate(w, ids)
        tag = numerical_digest(base)
        session = Session(ids)
        strict, _ = session.engine.run(ids, "full")
        specs = []
        for level in range(5):
            for g in range(4):
                for p in (1, len(ids) // 2, len(ids) - 1):
                    v = base[VALUE][:, level, g]
                    delta = v[0] - v[p]
                    full = counterfactual(w, ids, base, level, g, p, delta)
                    replay = suffix64(w, base, level, g, p, delta)
                    bad = counterfactual(w, ids, base, level, g, p, delta, stale=True)
                    first = first_stale(full, bad)
                    expected = (
                        first is None
                        if level == 4
                        else first is not None
                        and first[0] == VALUE
                        and first[1][:2] == [p, level + 1]
                    )
                    stale = error(full["logits"], bad["logits"])
                    ref = full["logits"]
                    prefix = np.array_equal(ref[:p].view("u8"), base["logits"][:p].view("u8"))
                    spot = error(ref[-1], last_only(w, base, g, p, delta)) if level == 4 else None
                    mix = error(full[MIX][:, level], predict_mix(base, level, g, p, delta))
                    vector = (strict[VALUE][0, level, g] - strict[VALUE][p, level, g]).tolist()
                    spec = dict(
                        site=VALUE, operation="add", layer=level, group=g, position=p, vector=vector
                    )
                    a = session.audited(ids, spec)
                    specs.append((spec, a))
                    fp32.append(dict(pilot=i, request=spec, **a))
                    observations.append(
                        dict(
                            pilot=i,
                            layer=level,
                            group=g,
                            position=p,
                            strict_equal=True,
                            prefix_equal=bool(prefix),
                            replay_max=error(ref, replay),
                            mix_max=mix,
                            stale_max=stale,
                            last_only=spot,
                            first_stale=json.dumps(first),
                            fault_at_write=expected,
                            stale_expected=level < 4,
                        )
                    )
        controls.append(isolation(ids, session, specs[0][0]))
        for spec, original in reversed(specs):
            if session.audited(ids, spec) != original:
                raise ValueError("order sensitivity")
        if numerical_digest(base) != tag or session.digest() != session._identity:
            raise ValueError("baseline changed")
        print(
            "pilot",
            i,
            "branches",
            len(specs),
            "including reverse order and fresh restore",
            flush=True,
        )
    with (root / "replay.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(observations[0]))
        writer.writeheader()
        writer.writerows(observations)
    save(root / "isolation.json", controls)
    save(root / "strict-branches.json", fp32)
    eligible = [r for r in observations if r["stale_expected"]]
    final = [r for r in observations if not r["stale_expected"]]
    stale_diffs = [r["stale_max"] for r in observations]
    errors = [
        j
        for j, r in enumerate(observations)
        if not r["prefix_equal"]
        or r["replay_max"] > 1.0e-9
        or (r["last_only"] or 0) > 1.0e-9
        or r["mix_max"] > 1.0e-9
        or not r["fault_at_write"]
        or (r["stale_max"] > 1.0e-9) != r["stale_expected"]
    ]
    summary = dict(
        branches=len(observations),
        suffix_max=max(r["replay_max"] for r in observations),
        mix_max=max(r["mix_max"] for r in observations),
        last_max=max(r["last_only"] for r in final),
        eligible=len(eligible),
        detected=sum(r["stale_max"] > 1.0e-9 for r in eligible),
        min_eligible=min(r["stale_max"] for r in eligible),
        final=len(final),
        final_stale_max=max(r["stale_max"] for r in final),
        median_stale=float(np.median(stale_diffs)),
        max_stale=max(stale_diffs),
        reversed=len(observations),
        interrupt_restore=len(controls),
        strict_bit_equal=sum(r["strict_equal"] for r in observations),
        first_stale_at_write=sum(r["fault_at_write"] for r in eligible),
        failures=errors,
        status="FAIL" if errors else "PASS",
    )
    save(root / "summary.json", summary)
    print(summary)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
