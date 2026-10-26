"""Check the validation run (model_leeching, seed 42, batch 1500) against the known-good numbers.

Usage: python experiments/e1_window_size/check_validation.py <results dir relative to repo root>
Exit code 0 = PASS, 1 = FAIL. Rates are % of 50 windows, so they move in steps of 2;
any difference at all means the environment does not reproduce the paper's code.
"""

import sys
from pathlib import Path

from compare_step0 import ROOT, SPLITS, read_rates

EXPECTED = {  # our output folder name -> expected rates in %
    "mmd": {"fpr": 0.0, "tpr_5": 100.0, "tpr_10": 100.0, "tpr_25": 100.0, "tpr_50": 100.0, "tpr_100": 100.0},
    "mahalanobis": {"fpr": 6.0, "tpr_5": 30.0, "tpr_10": 80.0, "tpr_25": 100.0, "tpr_50": 100.0, "tpr_100": 100.0},
}
RUN = "model_leeching_seed42_bs1500"


def main() -> int:
    results_dir = ROOT / sys.argv[1]
    ok = True
    for method, expected in EXPECTED.items():
        meta = results_dir / "outputs" / method / RUN / "metadata.json"
        if not meta.exists():
            print(f"{method:<12} MISSING {meta}")
            ok = False
            continue
        got = read_rates(meta)
        bad = [c for c in SPLITS if abs(got[c] - expected[c]) > 1e-9]
        ok = ok and not bad
        print(f"{method:<12} FPR {got['fpr']:5.1f}  TPR "
              + "/".join(f"{got[c]:.0f}" for c in SPLITS if c != "fpr")
              + ("   OK" if not bad else f"   MISMATCH in {', '.join(bad)} (expected "
                 + "/".join(f"{expected[c]:.0f}" for c in bad) + ")"))
    print("VALIDATION PASS" if ok else "VALIDATION FAIL - do not run anything else; send the logs to the project owner")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
