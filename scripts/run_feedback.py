"""Twelve weight updates in place of three (Fig. 4). Windows are listed in results/weight_feedback.json and are used again here."""
import json

import _path  # noqa: F401
from wristgap_ba import cli


def job(t):
    from wristgap_ba import feedback
    return feedback.run(*t)


def main():
    p = cli.parser(__doc__, solves=True, out="runs/weight_feedback.json")
    a = p.parse_args()
    cli.setup(a)
    from wristgap_ba import paths
    keys = [r["key"] for r in json.loads((paths.RESULTS / "weight_feedback.json").read_text())["rows"]]
    rows = [r for _, r in cli.pool(job, [(tuple(k[:-1]), k[-1]) for k in keys][:a.limit], a.workers)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(n_estimates=12, rows=rows)))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
