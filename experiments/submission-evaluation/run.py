"""Run the four-player Megagem submission tournament and write game results."""

import argparse
import csv
import json
import logging
import re
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations, islice
from pathlib import Path
from random import Random
from threading import local
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from decks import VALUE_CHARTS  # noqa: E402
from harness import play_game  # noqa: E402

PLAYERS = 4
VALUE_CHART = next(chart for chart in VALUE_CHARTS if chart.name == "A")
BOT_TIMEOUT = 1.0
DEFAULT_SEED = 42
DEFAULT_JOBS = 4
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "games.csv"

SEAT_FIELDS = [
    f"seat_{seat}_{field}" for seat in range(PLAYERS) for field in ("bot", "score")
]
FIELDS = [
    "game_id",
    "lineup_id",
    "rotation",
    "chart",
    "schedule_seed",
    "game_seed",
    "bot_seed",
    "bot_timeout_seconds",
    "parallel_games",
    "started_at_utc",
    "rounds",
    "elapsed_seconds",
    *SEAT_FIELDS,
    "winner_seats",
    "callback_failures",
]

worker_context = local()
failure_pattern = re.compile(r"Player (\d+) \(([^)]+)\): (\w+): (\w+): (.*)", re.DOTALL)


@dataclass(frozen=True)
class Fixture:
    lineup_id: int
    rotation: int
    seats: tuple[str, ...]
    game_seed: int
    bot_seed: int

    @property
    def game_id(self) -> str:
        return f"L{self.lineup_id:03d}-R{self.rotation}"

    def csv_metadata(self, schedule_seed: int, jobs: int) -> dict[str, str]:
        return {
            "game_id": self.game_id,
            "lineup_id": str(self.lineup_id),
            "rotation": str(self.rotation),
            "chart": VALUE_CHART.name,
            "schedule_seed": str(schedule_seed),
            "game_seed": str(self.game_seed),
            "bot_seed": str(self.bot_seed),
            "bot_timeout_seconds": str(BOT_TIMEOUT),
            "parallel_games": str(jobs),
            **{f"seat_{seat}_bot": name for seat, name in enumerate(self.seats)},
        }


def build_schedule(seed: int) -> list[Fixture]:
    import custom_bots

    entries = sorted(name for name in custom_bots.__all__ if name != "SmallBidBot")
    lineups = list(combinations(entries, PLAYERS))
    rng = Random(seed)
    seeds = iter(rng.sample(range(2**48), 2 * len(lineups)))
    fixtures = []
    for lineup_id, lineup in enumerate(lineups, start=1):
        order = tuple(rng.sample(lineup, PLAYERS))
        game_seed, bot_seed = next(seeds), next(seeds)
        for rotation in range(PLAYERS):
            seats = order[rotation:] + order[:rotation]
            fixtures.append(Fixture(lineup_id, rotation, seats, game_seed, bot_seed))
    rng.shuffle(fixtures)
    return fixtures


class FailureLog(logging.Handler):
    """Collect the harness's callback warnings in the game that emitted them."""

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        match = failure_pattern.fullmatch(message)
        if match is None:
            worker_context.failures.append({"message": message})
            return
        seat, bot, callback, error, detail = match.groups()
        worker_context.failures.append(
            {
                "seat": int(seat),
                "bot": bot,
                "callback": callback,
                "error": error,
                "message": detail,
            }
        )


def play_fixture(fixture: Fixture) -> dict[str, str]:
    import custom_bots

    worker_context.failures = []
    started_at = datetime.now(timezone.utc)
    started = perf_counter()
    result = play_game(
        PLAYERS,
        value_chart=VALUE_CHART,
        bots=[getattr(custom_bots, name) for name in fixture.seats],
        rng=Random(fixture.game_seed),
        bot_seed=fixture.bot_seed,
        bot_timeout=BOT_TIMEOUT,
    )
    return {
        "started_at_utc": started_at.isoformat(timespec="milliseconds"),
        "rounds": str(result.state.round_number),
        "elapsed_seconds": f"{perf_counter() - started:.6f}",
        **{
            f"seat_{seat}_score": str(score) for seat, score in enumerate(result.scores)
        },
        "winner_seats": json.dumps(result.winner_ids),
        "callback_failures": json.dumps(worker_context.failures),
    }


def read_completed(
    output: Path, schedule: list[Fixture], seed: int, jobs: int
) -> set[str]:
    expected = {
        fixture.game_id: fixture.csv_metadata(seed, jobs) for fixture in schedule
    }
    completed: set[str] = set()
    with output.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Unexpected CSV header in {output}")
        for row in reader:
            game_id = row["game_id"]
            metadata = expected.get(game_id)
            if (
                game_id in completed
                or metadata is None
                or any(row[key] != value for key, value in metadata.items())
                or any(not row[field] for field in FIELDS)
                or None in row
            ):
                raise ValueError(
                    f"CSV row {reader.line_num} does not match the schedule"
                )
            completed.add(game_id)
    return completed


def run(output: Path, seed: int, jobs: int, resume: bool) -> None:
    schedule = build_schedule(seed)
    if not schedule:
        raise ValueError("At least four registered submissions are required")
    completed = read_completed(output, schedule, seed, jobs) if resume else set()
    remaining = iter(
        fixture for fixture in schedule if fixture.game_id not in completed
    )
    total = len(schedule)
    print(f"{len(completed)}/{total} games complete. Writing to {output}", flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a" if resume else "x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        if not resume:
            writer.writeheader()
            stream.flush()

        worker_logger = logging.getLogger("bot_runner")
        handler = FailureLog(logging.WARNING)
        propagate = worker_logger.propagate
        worker_logger.addHandler(handler)
        worker_logger.propagate = False
        try:
            with ThreadPoolExecutor(max_workers=jobs) as executor:
                pending = {
                    executor.submit(play_fixture, fixture): fixture
                    for fixture in islice(remaining, jobs)
                }
                while pending:
                    finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        fixture = pending.pop(future)
                        writer.writerow(
                            fixture.csv_metadata(seed, jobs) | future.result()
                        )
                        stream.flush()
                        completed.add(fixture.game_id)
                        if len(completed) % 50 == 0 or len(completed) == total:
                            print(
                                f"{len(completed)}/{total} games complete", flush=True
                            )
                        next_fixture = next(remaining, None)
                        if next_fixture is not None:
                            pending[executor.submit(play_fixture, next_fixture)] = (
                                next_fixture
                            )
        finally:
            worker_logger.removeHandler(handler)
            worker_logger.propagate = propagate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="Results CSV path"
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="Schedule seed (default: 42)"
    )
    parser.add_argument(
        "--jobs", type=int, default=DEFAULT_JOBS, help="Parallel games (default: 4)"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue an existing results CSV"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        run(args.output, args.seed, args.jobs, args.resume)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Use --resume to continue the saved run.\n")
    except FileExistsError:
        parser.error(
            "Output already exists. Use --resume or choose a new --output path."
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
