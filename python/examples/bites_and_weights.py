"""What a bad bite does to a brain.

    python python/examples/bites_and_weights.py RUN_DIR [--seed K] [--checkpoint GEN]

Lives one generation of a run again, once as it was and once with
plasticity switched off, and prints four things from the arrays:

  1. how the share of good bites changes from the first half of life to
     the second, with and without plasticity
  2. how far the weights that change in life have moved from birth
  3. whether creatures that took more bad bites changed their weights more
  4. which units inside the brain answer most to a bad bite

It needs only numpy. Every number comes from the recording.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evolving_minds as em  # noqa: E402


def good_share(rec: em.Recording, ticks: slice) -> float:
    bites = rec.bites[ticks].astype(np.int64)
    good, bad = bites[:, :, 0].sum(), bites[:, :, 1].sum()
    return good / max(good + bad, 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_dir")
    p.add_argument("--seed", type=int)
    p.add_argument("--checkpoint", type=int)
    a = p.parse_args()

    run = em.Run(a.run_dir)
    rec = run.record(a.seed, a.checkpoint, weights_every=20)
    print(rec)
    print(f"matches the run's own log of this generation: {rec.matches_log}")
    print(rec.describe())

    # 1. Bites, by half of life, intact and with plasticity off.
    half = rec.ticks // 2
    first, second = slice(0, half), slice(half, rec.ticks)
    print("\n1. Share of bites that were good, first half of life then second half")
    lives = [("intact", rec)]
    if any(m["changes_in_life"] for m in rec.matrices.values()):
        lives.append(("plasticity off", run.record(a.seed, a.checkpoint, weights_every=20, lesion="plasticity")))
    for name, life in lives:
        net = (life.bites[:, :, 0].astype(np.int64).sum() - life.bites[:, :, 1].astype(np.int64).sum()) / life.creatures
        print(f"   {name:15} {good_share(life, first):.3f} then {good_share(life, second):.3f}   good minus bad bites a creature {net:.2f}")

    moving = [n for n, m in rec.matrices.items() if m["changes_in_life"]]
    if not moving:
        print(f"\nThe {rec.brain} brain has no weights that change in life, so there is nothing more to show.")
        return

    # 2. How far the changing weights have moved from birth.
    print("\n2. Mean distance of the changing weights from their value at birth")
    w = np.concatenate([rec.weights(n).reshape(len(rec.weight_ticks), rec.creatures, -1) for n in moving], axis=2)
    moved = np.abs(w - w[0]).mean(axis=2)  # [snapshots, creatures]
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        k = int(round(share * (len(rec.weight_ticks) - 1)))
        print(f"   tick {rec.weight_ticks[k]:5d}   {moved[k].mean():.4f}")

    # 3. Bad bites against weight change, creature by creature.
    bad = rec.bites[:, :, 1].astype(np.int64).sum(axis=0)
    r = np.corrcoef(bad, moved[-1])[0, 1] if bad.std() > 0 and moved[-1].std() > 0 else float("nan")
    print(f"\n3. Across the {rec.creatures} creatures, bad bites taken and weight change by the end of life: correlation {r:+.2f}")

    # 4. Units that answer to a bad bite: activity in the 10 ticks after it
    #    against the 10 ticks before, averaged over bites.
    span = 10
    ticks, who = np.nonzero(rec.bites[:, :, 1])
    keep = (ticks >= span) & (ticks < rec.ticks - span)
    ticks, who = ticks[keep], who[keep]
    print(f"\n4. Units that change most after a bad bite ({len(ticks)} bad bites, {span} ticks after against {span} before)")
    if len(ticks) == 0:
        print("   no bad bite far enough from either end of life")
        return
    units = np.asarray(rec.units)
    change = np.zeros(units.shape[2])
    for t, i in zip(ticks, who):
        change += units[t + 1 : t + 1 + span, i].mean(axis=0) - units[t - span : t, i].mean(axis=0)
    change /= len(ticks)
    names = [f"{g} {k}" for g, s in rec.groups.items() for k in range(s.stop - s.start)]
    for k in np.argsort(-np.abs(change))[:6]:
        print(f"   {names[k]:12} {change[k]:+.3f}")


if __name__ == "__main__":
    main()
