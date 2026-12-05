"""Undervisited Radar: rank games under 25k visits likeliest to pass 100k in 30 days.
Robust trend -> decaying-growth projection -> probit + late-riser -> kind
posterior -> logit-shift conditioning -> expected-points pick policy. Stdlib only."""
import json
import math
import os
import sys

W = [1.0 / math.log2(i + 1) for i in range(1, 12)]  # rank weights, 1-based via W[i-1]
CUM = [0.0]
for _w in W:
    CUM.append(CUM[-1] + _w)


def sigmoid(x):
    if x < -40.0:
        return 0.0
    if x > 40.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def clean_points(daily):
    # Nonzero (day, visits) points with spike regions removed: a >3x jump
    # starts a spike; days above 1.8x the pre-spike baseline are dropped.
    pts = [(i, v) for i, v in enumerate(daily) if v and v > 0]
    if len(pts) < 2:
        return pts
    keep = []
    prev = None
    base = None
    for i, v in pts:
        if base is not None and v > 1.8 * base:
            continue  # still inside the spike decay
        if prev is not None and v > 3.0 * prev:
            hist = [x for _, x in keep[-7:]] or [prev]
            base = median(hist)
            continue  # spike day itself
        base = None
        keep.append((i, v))
        prev = v
    return keep


def fit_trend(daily):
    """Robust log-linear fit. Returns (level at last day, slope, n points)."""
    pts = clean_points(daily)
    n = len(pts)
    last = len(daily) - 1
    if n == 0:
        return 0.0, 0.0, 0
    if n == 1:
        return float(pts[0][1]), 0.0, 1
    xs = [float(i) for i, _ in pts]
    ys = [math.log(v) for _, v in pts]

    def ls(px, py):
        m = len(px)
        mx = sum(px) / m
        my = sum(py) / m
        sxx = sum((x - mx) ** 2 for x in px)
        if sxx <= 0:
            return my, 0.0
        sxy = sum((x - mx) * (y - my) for x, y in zip(px, py))
        b = sxy / sxx
        return my - b * mx, b

    a, b = ls(xs, ys)
    keep = [(x, y) for x, y in zip(xs, ys) if abs(y - (a + b * x)) <= 0.6]
    if 2 <= len(keep) < n:
        a, b = ls([x for x, _ in keep], [y for _, y in keep])
        n = len(keep)
    level = math.exp(a + b * last)
    return level, b, n


def game_fields(g):
    visits = g.get("visits") or 0
    fav = g.get("favorites") or 0
    sess = g.get("avg_session_min") or 0.0
    age = g.get("days_since_release") or 14
    daily = g.get("daily_visits") or []
    daily = [v if isinstance(v, (int, float)) and v > 0 else 0 for v in daily]
    return visits, fav, float(sess), int(age), daily


def platform_drift(games):
    slopes = []
    for g in games:
        visits, _, _, _, daily = game_fields(g)
        if visits >= 25000 and len(daily) >= 5:
            _, b, n = fit_trend(daily)
            if n >= 5:
                slopes.append(b)
    return median(slopes) if slopes else 0.0


# Tuned constants (nested-LOSO validated; ANALISIS.md section 4).
SHRINK, TAU0, TAU_STAY, SESS_C = 2.86, 45.0, 0.651, 0.164
YOUNG_PRIOR, FLOOR_STAY, FLOOR_OFF, LVL_FLOOR = 0.015, 0.0208, -0.0187, 0.655
MU, SIGMA, SIGMA_Y, LR_DRIFT = 0.487, 0.668, 0.106, 15.2


def breakout_prob(g, drift):
    """Raw (unconditioned) breakout probability for one eligible game."""
    visits, fav, sess, age, daily = game_fields(g)
    lvl, r, n = fit_trend(daily)
    if lvl <= 0:
        return 0.0
    r = r * n / (n + SHRINK)
    fr = fav / visits if visits > 0 else 0.0
    stay = (fr - 0.05) / 0.03 + SESS_C * (sess - 13.0)
    tau = TAU0 * math.exp(TAU_STAY * stay)
    tau = min(120.0, max(1.5, tau))
    if age <= 5:
        prior = YOUNG_PRIOR * stay + drift
        w = age / 10.0
        r = w * r + (1.0 - w) * prior
        r = max(r, drift + FLOOR_STAY * stay + FLOOR_OFF)
        nz = [v for v in daily if v > 0]
        if nz:
            lvl = max(lvl, LVL_FLOOR * sum(nz) / len(nz))
    total = float(visits)
    day = lvl
    for t in range(1, 31):
        rate = drift + (r - drift) * math.exp(-(t - 0.5) / tau)
        day *= math.exp(rate)
        total += day
    sig = SIGMA + (SIGMA_Y if age <= 5 else 0.0)
    p = phi((math.log(max(total, 1.0) / 100000.0) - MU) / sig)
    late = sigmoid(-6.0 + 0.5 * (stay + 0.7 * math.log(max(lvl, 1.0) / 300.0)
                                  + LR_DRIFT * drift))
    return p + (1.0 - p) * late


# Week kinds: (expected breakouts, breakout-count range for the policy).
KINDS = {
    "nothing": (0.0, [0]),
    "quiet": (2.58, [2, 3, 4]),
    "normal": (5.59, [4, 5, 6, 7, 8]),
    "viral": (13.97, list(range(11, 19))),
}
NOTHING_T = -0.0180  # nothing-week drift threshold


def kind_posterior(drift, best_raw):
    pn = sigmoid((NOTHING_T - drift) / 0.0025)
    if best_raw < 0.10:
        pn = pn + (1.0 - pn) * 0.5
    pv = sigmoid((drift - 0.012) / 0.003)
    rest = max(0.0, 1.0 - pn - pv)
    share_n = sigmoid((drift + 0.001) / 0.003)
    post = {"nothing": pn, "viral": pv,
            "normal": rest * share_n, "quiet": rest * (1.0 - share_n)}
    tot = sum(post.values()) or 1.0
    return {k: v / tot for k, v in post.items()}


def condition(probs, target):
    """Logit-shift probs so they sum to target (order preserved)."""
    if not probs:
        return probs
    target = min(max(target, 0.0), float(len(probs)))
    logits = [math.log(p / (1.0 - p)) for p in
              (min(max(x, 1e-9), 1.0 - 1e-9) for x in probs)]
    lo, hi = -30.0, 30.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s = sum(sigmoid(x + mid) for x in logits)
        if s < target:
            lo = mid
        else:
            hi = mid
    shift = 0.5 * (lo + hi)
    return [sigmoid(x + shift) for x in logits]


def expected_points(probs, post, k):
    """Exact expected hidden points for listing the top-k picks."""
    if k == 0:
        return 5.0 * post["nothing"]
    top = probs[:k]
    # Hit-pattern probabilities under independent Bernoulli(top).
    patterns = [(0, 1.0)]  # (bitmask over ranks, probability)
    for i, p in enumerate(top):
        nxt = []
        for mask, pr in patterns:
            nxt.append((mask, pr * (1.0 - p)))
            nxt.append((mask | (1 << i), pr * p))
        patterns = nxt
    total = 0.0
    for kind, pk in post.items():
        if pk <= 0 or kind == "nothing":
            continue  # any pick scores 0 on a nothing-week
        counts = KINDS[kind][1]
        exp_kind = 0.0
        for mask, pr in patterns:
            if pr <= 0:
                continue
            hits = bin(mask).count("1")
            earned = sum(W[i] for i in range(k) if mask >> i & 1)
            for t0 in counts:
                t = max(t0, hits)
                denom = CUM[max(k, min(t, 10))]
                score = earned / denom if denom > 0 else 0.0
                pts = 2.0 * ((score >= 0.2) + (score >= 0.4) + (score >= 0.6))
                exp_kind += pr * pts / len(counts)
        total += pk * exp_kind
    return total


def solve(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    cand = []
    for g in games:
        visits, _, _, _, _ = game_fields(g)
        gid = g.get("id")
        if isinstance(gid, str) and visits < 25000:
            cand.append((gid, breakout_prob(g, drift)))
    if not cand:
        return []
    cand.sort(key=lambda x: (-x[1], x[0]))
    raw = [p for _, p in cand]
    post = kind_posterior(drift, raw[0])
    target = sum(post[k] * KINDS[k][0] for k in post)
    probs = condition(raw, target)
    best_k, best_v = 0, expected_points(probs, post, 0)
    for k in range(1, min(10, len(cand)) + 1):
        v = expected_points(probs, post, k)
        if v > best_v + 1e-12:
            best_k, best_v = k, v
    return [gid for gid, _ in cand[:best_k]]


def run_file(in_path, out_path):
    try:
        with open(in_path, "rb") as f:
            snap = json.loads(f.read().decode("utf-8-sig"))
        ranked = solve(snap)
    except Exception:
        ranked = []
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


def main(argv):
    if len(argv) >= 3:
        run_file(argv[1], argv[2])
        return
    in_dir, out_dir = "/input", "/output"
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if name.endswith(".in"):
            run_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, name[:-3] + ".out"))


if __name__ == "__main__":
    main(sys.argv)
