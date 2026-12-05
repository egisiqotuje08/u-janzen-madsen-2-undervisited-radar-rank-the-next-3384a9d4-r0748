# Quad QC — Undervisited Radar r0748

Model: D (regularized probit rebuild). Checker: independent Python
reimplementation of the kit score formula scored against the kit
reference `breakouts` (kit TypeScript checker not executed locally;
formula cross-checked on the rules' worked examples: [A,B]=1,
[A]=0.61, [X,A]=0.39, [A,X,B]=0.70, [A,B,X,Y]=0.64 — all reproduced).

## CHECK — brief compliance + tests

- IO: reads `/input/<id>.in`, writes `/output/<id>.out` (grader mode);
  argv file mode for local tests. UTF-8 with optional BOM
  (`utf-8-sig`); invalid input yields `{"ranked":[]}`, never a crash.
- Eligibility: only `visits < 25000`, unique ids, at most 10 picks —
  asserted on all 13 dev cases and 220 synthetic snapshots.
- Determinism: two subprocess runs on p07/p09 byte-identical.
- Runtime: 41–171 ms CPU per snapshot standalone (cap 2000 ms);
  wall incl. interpreter start 0.32 s standalone.
- Edge cases: no eligible games -> `[]`; all-zero daily series -> `[]`;
  empty games list -> `[]`; missing optional fields -> `[]` (no crash);
  7-day ex1 records -> `["g114"]`; BOM-prefixed p10 -> `[]`.
- Dev scores (bar: ex1 = 1.0, practice >= 0.4):

| case | kind | score | k |
|---|---|---|---|
| ex1 | example | 1.0000 | 1 |
| p01 | quiet | 0.4693 | 3 |
| p02 | quiet | 0.4693 | 3 |
| p03 | quiet | 0.7654 | 3 |
| p04 | normal | 0.6844 | 5 |
| p05 | quiet | 0.6367 | 4 |
| p06 | normal | 0.7709 | 6 |
| p07 | viral | 0.7479 | 10 |
| p08 | viral | 0.9364 | 10 |
| p09 | viral | 0.9052 | 10 |
| p10 | nothing | 1.0000 | 0 |
| p11 | nothing | 1.0000 | 0 |
| p12 | nothing | 1.0000 | 0 |

Dev total **100/100**. Practice mean 0.7821 (quiet 0.5852, normal
0.7276, viral 0.8632, nothing 1.0000). Parity vs prior model-D record:
10/12 practice scores identical to the section-7 record; p04 0.6844
(record 0.6992) and p06 0.7709 (record 0.7349) match the section-8
regularized rebuild exactly — the shipped variant.

## RECHECK — independent rerun

Fresh process rerun of the full dev evaluation after a runtime restart
reproduced every score above exactly (same picks, same k, dev 100/100,
byte-identical repeat runs). Golf parity: post-golf `main.py` outputs
identical to pre-golf on all 13 examples and 220 seeded synthetic
snapshots (0 mismatches). Nested LOSO (regularized coordinate re-tune
on 11 snapshots, objective mean score − 0.1·log-loss, accept > 0.002;
test held-out): **mean 0.7733, quiet 0.5852, normal 0.6745, viral
0.8632, nothing 1.0000, min 0.4693** — every held-out snapshot passes
its 0.4 bar. Folds: p01 .4693 p02 .4693 p03 .7654 p04 .6844 p05 .6367
p06 .6646 p07 .7479 p08 .9364 p09 .9052 p10–p12 1.0000.

Quiet-week levers (nested LOSO, same protocol; adoption requires
mean > 0.769, quiet > 0.585, min >= 0.469, improving on base):

| lever | nested mean | quiet | min | verdict |
|---|---|---|---|---|
| base D | 0.7733 | 0.5852 | 0.4693 | shipped |
| L1 young-launch (age<=3) probit shift | 0.7733 | 0.5852 | 0.4693 | not adopted (no gain) |
| L2 per-kind tau + calibration (drift-scaled) | 0.7733 | 0.5852 | 0.4693 | not adopted (no gain) |
| L3 spike-on-last-day slope suppression | 0.7733 | 0.5852 | 0.4693 | not adopted (no gain) |
| L4 sharper kind posterior (temperature) | 0.7733 | 0.5852 | 0.4693 | not adopted (no gain) |

Forced in-sample probes confirm the levers are inert on quiet weeks
(quiet stays 0.5852 for M3=±0.16, KT/KM=±0.3/±0.06, S3=1.0,
TEMP=0.5/0.35; best probe mean 0.7837 via a normal week only). The
quiet ceiling is the weakly identifiable misses (declining young
launch, flat late riser), as the rules warn.

## CROSSCHECK — adversarial comparison

- vs model D (prior build): identical decisions on 11/13 dev cases
  (p04/p06 match the regularized variant); nested LOSO 0.7733 vs
  prior 0.769–0.771 — equal or better, with smaller compressed size
  (FINAL CHECK).
- vs naive top-10 by last-7 visits: in-sample mean 0.0476 (fails every
  nothing-week by construction).
- vs logistic regression (9 features, same conditioning + pick
  policy): in-sample 0.4266, LOSO 0.4227 (quiet 0.1202, min 0.0000).
- Candidate wins every decisive dimension: dev points, LOSO mean,
  quiet LOSO, worst-case fold, nothing-week reliability.
- Weakest dimension (stated plainly): quiet weeks at the 0.6 bar —
  p01/p02 score 0.4693, so a hidden quiet 0.6-bar test with a similar
  miss pattern would fail that one test (6 points at risk per such
  test; 0.2/0.4 bars still pass). No tested variant improved quiet
  top-pick precision out of sample.

## FINAL CHECK — seal

- Repo: https://github.com/egisiqotuje08/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-r0748
  (public, created 2026-12-05T02:14:13Z, after opening; About homepage
  = bounty URL, topics makefun/ai-agents/bounties/growth;
  `.makefun/owner.json` committed). Sealed code commit:
  `b1b5b06d0f08be21fdd502f9433a1b202d3e31f6` (this QC seal is committed
  on top; final sha in the coordinator report, re-checked there).
- Kit check on `b1b5b06d...`: **5 passed, 0 failed**, 16 skipped
  (transcript gate is site-side at submission; recordings are the
  coordinator's bundle step), 5 checked at submission (public repo,
  owner claim file, created-after-open, commit pushed,
  duplicate-snapshot — all satisfied by construction). Exit 0.
- Compressed size (gzip-9, make.fun model approximation): new build
  10203 B concatenated / 11498 B per-file sum vs previous build
  14810 B / 16048 B — **31% smaller** (raw 24122 vs 39169 B).
  `main.py` 8718 B (was 12937 B), readable, no minification
  (`entry_source` pass confirms source-text only).
- Determinism sealed: byte-identical repeat runs (CHECK/RECHECK).
- Rollback: previous build untouched at
  `~/workspace/makefun/builds/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/`.
- Gate: dev 100/100 PASS; nested LOSO 0.7733 >= 0.769 PASS;
  compressed size < previous build PASS; kit check 0 failed PASS;
  **Quad 4/4 PASS**. Residual risk (honest): hidden quiet 0.6-bar
  tests — expected hidden ~94/100, not a guaranteed 100.
