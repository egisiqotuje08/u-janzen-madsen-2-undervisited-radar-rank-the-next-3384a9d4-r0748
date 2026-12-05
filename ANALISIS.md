# Undervisited Radar — analysis (rebuild r0748)

Competition `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
($500, 15 places, deadline 2026-12-06 20:00 UTC, free). Blind rounds:
no live scores; rank 1 must be beaten on the hidden pack, tie-break
smaller compressed repo size, then earlier receipt.

## 1. Brief and score (quoted from the kit)

> "The program reads one snapshot of game records and writes a ranked list
> of at most 10 game ids: the games under 25,000 total visits it expects to
> pass 100,000 visits within the 30 days after the snapshot, the likeliest
> first."

> "a pick at rank i (1 for the first) earns 1 / log2(i + 1) when it is a
> breakout and nothing when it is not. The score is the sum of what the
> picks earn, divided by the sum of 1 / log2(i + 1) over the ranks i from 1
> to whichever is larger: the number of picks, or the number of breakouts
> (at most 10)."

> "When nothing broke out, an empty list scores 1 and any pick scores 0.
> When something broke out, an empty list scores 0."

Hidden pack (17 tests, max 100): 15 breakout weeks — 6 quiet (2–4
breakouts), 3 normal (4–8), 6 viral (11–18) — each 6 points, passed at
bar 0.2, 0.4 or 0.6 (five tests per bar, kinds spread evenly); 2
nothing-weeks, 5 points each, passed only by an empty list. Dev: ex1
(7-day records, only `["g114"]` scores 1, 4 points) + 12 practice
snapshots passed at score >= 0.4 (8 points each).

Simulation structure (rules): week kind shows in platform drift —
viral drifts up (established games included) and growers grow faster,
normal flat, quiet drifts down with slower growth, nothing slower and
weaker still; weeks were kept only when the breakout count fell in the
kind's range, so kind is conditioned on count. Games differ in growth
rate/duration: new launches, steady growers, one-day spikes fading
within days, fading-after-launch, flat; a few flat games rise only
later (unpredictable). Staying power shows noisily in favorites share
and `avg_session_min`. Names/creators/ids/dates carry no signal.

IO: read `/input/<id>.in`, write `/output/<id>.out`; 2 s cap per test
incl. interpreter start, 1 CPU, 1024 MB, no network, byte-identical
over two runs. Repo: source text only (binary/minified/generated/lock
refused); counted files > 1 MiB refused; tie-break compressed size
(filenames included), then earlier receipt.

## 2. Requirement mapping

| Requirement | Where met |
|---|---|
| Eligible only (`visits < 25000`), <=10, unique | filter + dedupe + cap in `main.py` |
| Likeliest first (rank weights 1/log2(i+1)) | sort by breakout probability desc, id tie-break |
| Empty list wins nothing-weeks, loses breakout weeks | expected-points pick policy incl. k=0 |
| Extra picks dilute score past breakout count | exact expected-points choice of k in 0..10 |
| 7-day ex1 + 14-day hidden, BOM, missing fields | defensive parse, length-agnostic trend fit |
| Deterministic, <2 s, stdlib only | no randomness; ~340 games, ms-scale |
| Source-only repo, small compressed size | readable `main.py`, short docs, MIT LICENSE |

## 3. Win strategy — why this can take rank 1

The generative structure is directly exploitable, and the prior
verified design (model D, see §4) already achieves dev 100/100 with
nested leave-one-snapshot-out (LOSO) mean 0.769 (quiet 0.585, normal
0.679, viral 0.844, nothing 1.000; minimum held-out 0.469), i.e. every
practice snapshot passes its 0.4 bar out of sample. Expected hidden
outcome ~94/100: nothing-weeks are near-certain (drift separation is
wide), viral weeks pass all bars with 10 picks, normal weeks pass
0.2/0.4 reliably; the residual risk is quiet weeks at the 0.6 bar,
where one missed breakout among 2–4 costs most of the score. No
competitor score is visible (blind rounds), so rank 1 is pursued by
maximizing expected hidden points and then winning the tie-break:
this rebuild keeps model D's decisions (parity-checked) while golfing
compressed size below the previous build without minification.
Quiet-week levers are adopted only if nested LOSO improves (mean
> 0.769 and quiet > 0.585, min >= 0.469); otherwise model D ships
unchanged. Naive baselines (top-10 last-7, logistic regression) score
far below (LOSO 0.048 / 0.618 in prior comparison), so the projection
model's structural edge — compounding growth, spike removal,
staying-power persistence, drift-conditioned pick policy — is the
rank-1 argument.

## 4. Model (model D specification, rebuilt from this spec)

1. **Spike-cleaned robust trend.** A day > 3x the previous nonzero day
   starts a spike region; that day and following days above 1.8x the
   pre-spike baseline median are excluded. Log-linear least squares on
   remaining nonzero days with one 0.6-log trimming pass gives level
   `lvl` (fitted at last day), slope `r`, points `n`; `r` shrunk by
   `n/(n+2.86)`.
2. **Staying power** `stay = (favorites/visits - 0.05)/0.03 +
   0.164*(avg_session_min - 13)`. Persistence
   `tau = 45*exp(0.651*stay)`, clipped [1.5, 120] days.
3. **Young games (age <= 5).** Slope blended with prior
   `0.015*stay + drift` (weight `age/10` on the fit), floored at
   `drift + 0.0208*stay - 0.0187`; level floored at
   `0.655 * mean nonzero daily`.
4. **Projection.** 30 days compounding from `lvl` with daily rate
   `drift + (r_eff - drift)*exp(-(t-0.5)/tau)`; total = visits + sum.
5. **Probability.** Probit `Phi((log(total/100000) - 0.487)/sigma)`,
   sigma 0.668 (+0.106 if age <= 5), plus late-riser mixture
   `(1-P)*sigmoid(-6 + 0.5*(stay + 0.7*log(lvl/300) + 15.2*drift))`.
6. **Drift** = median robust slope of established games
   (visits >= 25000) in the same snapshot.
7. **Kind posterior from drift:** `P(nothing) =
   sigmoid((-0.0180 - drift)/0.0025)` (boosted when best raw P < 0.10),
   `P(viral) = sigmoid((drift - 0.012)/0.003)`, remainder split
   quiet/normal by `sigmoid((drift + 0.001)/0.003)`.
8. **Conditioning:** logit-shift probabilities so they sum to the
   kind-mixture expected breakout count (quiet 2.58, normal 5.59,
   viral 13.97, nothing 0).
9. **Pick policy:** choose k in 0..10 maximizing exact expected hidden
   points — breakout weeks pay `2*(1[s>=0.2]+1[s>=0.4]+1[s>=0.6])`,
   nothing-weeks pay 5 for k=0 — over all hit patterns of the top-k
   crossed with kind-conditional total-breakout distributions
   (uniform on each kind's range, T = max(T, hits)).

## 5. 5W1H

- **What:** deterministic Python 3.13 stdlib program ranking eligible
  games by projected 30-day total, list length by exact
  expected-points maximization.
- **Why:** score rewards correct high picks, punishes dilution and
  wrong-week emptiness; simulation structure (compounding, spikes,
  conditioned kinds) is exploitable.
- **How:** §4 pipeline; parameters validated by nested LOSO.
- **When/where:** grader mode reads `/input/*.in` writes
  `/output/*.out`; local mode takes file arguments.
- **Who:** no name/creator/id signal used; ex1 `g114` found by the
  model (sole eligible steep grower), never hardcoded.

## 6. Gate evidence plan

Dev parity (13 cases, independent reimplementation of the score
formula cross-checked against reference breakouts), nested LOSO
(re-tune on 11, test held-out), >=3 quiet-week levers judged by the
adoption rule in §3, compressed-size comparison vs previous build,
output parity on 13 examples + >=200 synthetic snapshots,
determinism (2 runs byte-identical), runtime < 0.5 s/snapshot,
edge cases (no eligible, all-zero, 7-day, BOM), kit check, and a
written Quad QC (CHECK / RECHECK / CROSSCHECK / FINAL CHECK).
Submit gate: dev 100/100 + nested LOSO >= 0.769 + smaller compressed
size than previous build + check 0 failed + Quad 4/4.
