"""Freeze the holdout once, and check it (Session 05).

    card-fraud-holdout freeze   compute the fingerprint of the 2016 holdout,
                                write it into config.yaml (only if empty) and
                                save the canonical table for inspection
    card-fraud-holdout check    exit 0 if the holdout matches config.yaml, 2 if not

Freezing is a deliberate, one-off act. The command refuses to overwrite a
fingerprint that is already recorded: a holdout that changes has to be
re-frozen on purpose, by editing config.yaml, with the reason in an ADR.
"""

import argparse
import logging
import os
import re
import sys

from card_fraud.config import load_config
from card_fraud.logging_setup import setup_logging
from card_fraud.pipeline import prepare
from card_fraud.splits import canonical_table, fingerprint

logger = logging.getLogger(__name__)

EMPTY_SHA_LINE = re.compile(r'^(\s*sha256:\s*)""\s*$', re.MULTILINE)


def write_fingerprint(config_path, sha: str) -> bool:
    """Replace the empty holdout sha256 line in config.yaml. False if none is empty."""
    text = config_path.read_text(encoding="utf-8")
    new, count = EMPTY_SHA_LINE.subn(lambda m: f'{m.group(1)}"{sha}"', text, count=1)
    if not count:
        return False
    config_path.write_text(new, encoding="utf-8")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description="Freeze or check the 2016 holdout.")
    parser.add_argument("action", choices=["freeze", "check"])
    args = parser.parse_args(argv)

    setup_logging(os.environ.get("LOG_LEVEL", "INFO"))
    config = load_config()
    prep = prepare(config, features=False)
    mask = prep.masks["holdout"]
    sha = fingerprint(prep.tx, mask)
    recorded = (config["holdout"].get("sha256") or "").strip()
    rows, fraud = int(mask.sum()), int(prep.y.loc[mask].sum())

    print(f"Holdout {config['holdout']['start']} to {config['holdout']['end']}: "
          f"{rows:,} labelled rows, {fraud:,} fraud")
    print(f"SHA-256 {sha}")

    if args.action == "check":
        if not recorded:
            print("No fingerprint recorded yet: run card-fraud-holdout freeze")
            sys.exit(2)
        if sha != recorded:
            print(f"CHANGED: config.yaml records {recorded}")
            sys.exit(2)
        print("Unchanged: matches config.yaml")
        sys.exit(0)

    # freeze
    if recorded:
        if recorded == sha:
            print("Already frozen with this fingerprint: nothing to do")
            sys.exit(0)
        print(f"Refusing to overwrite the recorded fingerprint {recorded}. "
              "Re-freezing is a deliberate change: edit config.yaml and record why in an ADR.")
        sys.exit(2)

    out = config["paths"]["processed_dir"] / "holdout_2016.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(canonical_table(prep.tx, mask), encoding="utf-8")
    config_path = config["paths"]["project_root"] / "config" / "config.yaml"
    if not write_fingerprint(config_path, sha):
        print(f"Could not find an empty 'sha256: \"\"' line in {config_path}: paste the value by hand")
        sys.exit(1)
    print(f"Frozen: fingerprint written to {config_path}; canonical table saved to {out} (not committed)")
    sys.exit(0)


if __name__ == "__main__":
    main()
