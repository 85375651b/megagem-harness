# Megagem submission evaluation

## Results

**MarketReader finished first**, averaging **+4.75 coins** relative to its
tables. UltimateBot averaged **+4.72 coins**, a gap of 0.03 coins per game. Both
won **205 of 480 games**. In their 144 shared games, UltimateBot outscored
MarketReader 76 times, MarketReader outscored UltimateBot 63 times, and their
scores tied 5 times.

| Rank | Bot | Mean margin (coins) | Wins | Mean final score |
| ---: | --- | ---: | ---: | ---: |
| 1 | MarketReader | +4.75 | 205 (42.7%) | 53.34 |
| 2 | UltimateBot | +4.72 | 205 (42.7%) | 53.19 |
| 3 | YaleBot | +1.83 | 180 (37.5%) | 50.73 |
| 4 | ValueLiquidityBot | +1.80 | 153 (31.9%) | 50.90 |
| 5 | AggressiveBot | +1.69 | 141 (29.4%) | 50.23 |
| 6 | AdaptiveBot | +0.91 | 120 (25.0%) | 49.42 |
| 7 | FinanceAwareAdaptiveBot | −1.23 | 91 (19.0%) | 47.98 |
| 8 | LoanAwareAdaptiveBot | −1.75 | 84 (17.5%) | 47.71 |
| 9 | ConservativeAdaptiveBot | −2.88 | 63 (13.1%) | 45.84 |
| 10 | ValuationBot | −3.61 | 75 (15.6%) | 44.74 |
| 11 | SamplingBot | −6.23 | 54 (11.2%) | 42.11 |

The November 30, 2026 evaluation used submissions at `6679802`, schedule seed
`42`, and four concurrent games. All 1,320 games finished in 15.5 minutes. The
official run logged zero callback failures, and 50 games had tied winners. An
earlier attempt was stopped during a host load spike and the full schedule was
restarted.

![Average score margin by bot, in leaderboard order](results/mean-margin.png)

The score-margin distributions show how much individual games varied around
those averages. The boxes cover the middle half of each bot's margins and the
whiskers span the 5th to the 95th percentile.

![Distribution of score margins by bot](results/margin-distribution.png)

The heatmap compares scores in games where two bots shared a table. Each
pair shared 144 games. A tied score contributes half to each bot in the
heatmap.

![Share of score comparisons won in shared games for every pair of bots](results/head-to-head.png)

## Tournament rules

The tournament uses all 11 bot entries exported from `src/custom_bots.py`,
excluding the `SmallBidBot` example. Each of the 330 distinct four-bot lineups
plays four games on Chart A, the harness default. Every bot plays 480 games,
120 in each seat. Every pair of bots shares 144 games.

The schedule shuffles each lineup's initial seating and plays all four cyclic
rotations. The four games share a game seed and a separate bot seed. This keeps
the opening deal and bot random streams fixed by seat while each entrant takes
each seat once. Every lineup gets its own pair of seeds. Fresh bot workers start
every game, so previous opponents and execution order cannot carry bot memory
into a game.

Each callback has a **one-second wall-clock budget**, including transport and
checkpointing. The harness applies its normal fallbacks and worker recovery.
Games with callback failures count toward the standings, and the CSV records
the warnings associated with each game.

The leaderboard ranks bots by **mean score above the table average**, in coins.
The harness's final score includes coins, gems, missions, and financial cards.
For each appearance, subtract the mean of all four final scores from the bot's
score, then average those differences over its 480 games. A score of 70 at a
table averaging 50 contributes +20 coins. A score of 35 at that same table
average contributes −15 coins.

Games won break ties in the mean margin. Each bot tied for a game's highest
score receives one full win, as in the harness example. Bots that tie on both
measures share a rank.

## Run and analyze

Run from the repository root with Python 3.10 or later. The runner uses the
standard library and requires no package installation.

```sh
python3 experiments/submission-evaluation/run.py --seed 42 --jobs 4 --output my-games.csv
```

The runner writes one CSV row as each game finishes. To resume an interrupted
run, use the same command with `--resume`, the same submissions, seed, and job
count. Use a separate output path for a new run. The default CSV path is
`results/games.csv` beside the script.

The [results CSV](results/games.csv) records lineup and rotation IDs, seat
assignments, seeds, chart, timeout, parallel game limit, UTC start time, wall
time, rounds, final scores, winning seats, and callback failures. Seat IDs are
zero-based.
Winning seats and callback failures are JSON lists inside their CSV fields.
Each logged callback failure includes its seat, bot, callback, error type, and
message.

Open [the analysis notebook](analysis.ipynb) with Jupyter and run all cells
using a Python kernel with pandas and Matplotlib. The notebook verifies the
complete schedule, builds the leaderboard from the raw game results, and
recreates the charts. To analyze another complete run, change `GAMES_CSV` in
the notebook's setup cell.
