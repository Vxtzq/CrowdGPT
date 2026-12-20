"""Fetch the public numbers behind the figures and write them as plain tables in data/.

Run it to refresh the snapshot, then ./build.sh to redraw. Only aggregate figures are kept:
losses, steps and lags, never names.
"""

import json
import math
import pathlib
import statistics
import urllib.request

API = "https://server.crowdgpt.net"
OUT = pathlib.Path(__file__).parent / "data"


def get(path):
    with urllib.request.urlopen(API + path, timeout=30) as r:
        return json.load(r)


def write(name, header, rows):
    (OUT / name).write_text(header + "\n" + "".join(" ".join(map(str, r)) + "\n" for r in rows))


def main():
    OUT.mkdir(exist_ok=True)
    hist = get("/api/loss_history?rounds=500")
    write(
        "rounds.dat",
        "step loss lo hi",
        [
            (r["step"], r["loss"], r["lossMin"], r["lossMax"])
            for r in hist["rounds"]
            if r.get("applied") and r.get("loss") is not None
        ],
    )
    pools = sorted((p["step"], p["loss"]) for p in hist["pools"] if p.get("loss") is not None)
    # one zero-length segment per pool, so the scatter is a single SVG path
    write("pools_dots.dat", "step loss", [x for s, l in pools for x in ((s, l), (s, l), ("nan", "nan"))])
    w, h = 151, 75
    med = []
    for i in range(h, len(pools) - h, 10):
        win = sorted(l for _, l in pools[i - h : i + h + 1])
        med.append((pools[i][0], round(statistics.median(win), 4)))
    write("pools_med.dat", "step med", med)

    lags = []
    for e in get("/api/public_log")["events"]:
        if e.get("type") == "aggregation" and e.get("poolLag"):
            lags += json.loads(e["poolLag"])
    write("lags.dat", "lag", [(l,) for l in lags])
    (OUT / "pool_lag_stats.json").write_text(json.dumps(get("/api/stats").get("poolLag"), indent=1) + "\n")

    # the two server formulas, from server.py (_server_lr and _stale_pool_scale)
    write(
        "lr.dat",
        "step mult",
        [
            (s, round(0.7 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1, s / 50000)))), 5))
            for s in range(0, 60001, 500)
        ],
    )
    write("damp.dat", "lag s", [(l, round(1 / (1 + l / 32), 5)) for l in range(121)])


if __name__ == "__main__":
    main()
