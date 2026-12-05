# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Reads one snapshot of game records and ranks the games under 25,000 visits
most likely to pass 100,000 visits within 30 days.

## Approach

Spike-cleaned robust log-linear trend per game; 30-day projection with
growth decaying toward platform drift at a staying-power-scaled rate;
probit breakout probability plus a late-riser mixture; week kind from
established-game drift; probabilities logit-shifted to the kind's expected
breakout count; list length (0–10) by exact expected-points maximization
under the `1/log2(i+1)` score. Parameters validated by nested
leave-one-snapshot-out cross-validation. Details: [ANALISIS.md](ANALISIS.md).

Dev: 100/100 points (ex1 + 12 practice snapshots, independent checker
reimplementation; see QUAD-QC.md). Python 3.13 stdlib only, deterministic.

## Run

```
python3 main.py                  # grader mode: /input/*.in -> /output/*.out
python3 main.py in.in out.out    # local mode
```

## License

MIT — see [LICENSE](LICENSE).
