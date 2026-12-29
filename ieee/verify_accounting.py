"""Replay the CIFAR-10 single-model PRV budgets reported in Table I.

The original sweep records budgets. The later controls also log step counts,
sampling rates and accountant histories. Use the paper's fixed schedule for
both and verify it against those extra logs. No checkpoint loading is needed.
"""
import json
from collections import defaultdict
from pathlib import Path

from opacus.accountants.prv import PRVAccountant

RESULTS = Path(__file__).resolve().parents[1] / "experiments" / "cifar10" / "results"
PER_EPOCH = 78
RATE = 1 / PER_EPOCH
STEPS = 50 * PER_EPOCH
DELTA = 1e-5


def read(filename):
    return json.loads((RESULTS / filename).read_text(encoding="utf-8"))


def main():
    controls = read("controls_sweep.json")["results"]
    assert len(controls) == 21
    for row in controls:
        s = row["noise_multiplier"]
        assert row["steps_per_epoch"] == PER_EPOCH and row["sample_rate"] == RATE
        assert row["total_optimizer_steps"] == STEPS
        assert row["accountant_history"] == [[s, RATE, STEPS]]
        assert row["delta"] == (DELTA if s else None)

    original = read("multisignal_attack.json")["checkpoints"]
    extra = read("controls_attack.json")["checkpoints"]
    rows = original + extra
    assert len({(r["config_key"], r["seed"]) for r in rows}) == len(rows) == 66
    logged = {(r["config_key"], r["seed"]): r["epsilon"] for r in controls}
    assert logged == {(r["config_key"], r["seed"]): r["epsilon"] for r in extra}
    budgets = defaultdict(list)
    for row in rows:
        s = row["noise_multiplier"]
        if s:
            budgets[s].append(row["epsilon"])
        else:
            assert row["epsilon"] is None
    assert len(budgets) == 9 and sum(map(len, budgets.values())) == 45

    for sigma in sorted(budgets, reverse=True):
        accountant = PRVAccountant()
        for _ in range(STEPS):
            accountant.step(noise_multiplier=sigma, sample_rate=RATE)
        epsilon = accountant.get_epsilon(delta=DELTA)
        err = max(abs(value - epsilon) for value in budgets[sigma])
        print(f"sigma={sigma:g}, epsilon={epsilon:.8f}, "
              f"n={len(budgets[sigma])}, max error={err:.3g}")
        # The archived budgets were rounded to six decimal places.
        assert err < 5.01e-7
    print("Verified 21 control histories and 45 CIFAR-10 PRV budgets.")


if __name__ == "__main__":
    main()
