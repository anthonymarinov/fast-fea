"""Count equal-order reduced factors ready on different streams in an Nsight trace."""

import argparse
import json
import sqlite3
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from measure import HERE, require
from suite_profile import read_cases, response_hash


def analyze(db, workers, expected):
    """Use the end of the last projection before GETRF as the matrix ready time."""
    kernels = db.execute("""
        SELECT s.value, k.start, k.end, k.streamId, k.gridX, k.contextId, k.deviceId
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
        WHERE s.value IN ('frame_project','frame_project_short','getrf_pivot') ORDER BY k.start
    """)
    projected = {}
    by_order = defaultdict(list)
    contexts = set()
    streams = set()
    for op, start, end, stream, grid, context, device in kernels:
        require(end > start and grid > 0, "invalid kernel activity")
        contexts.add((context, device))
        if op in ("frame_project", "frame_project_short"):
            # Projections for solves with an existing factor have no following GETRF.
            projected[stream] = end, grid, 4 if op == "frame_project" else 1024
        else:
            require(stream in projected, "pivot without a projection")
            ready, blocks, entries = projected.pop(stream)
            # GETRF launches n blocks. The projection uses four warps per
            # block or 1,024 individual threads for the short-row kernel.
            require(
                ready <= start and blocks == (grid * grid + entries - 1) // entries,
                "unexpected GETRF grid or time",
            )
            by_order[grid].append((ready, stream))
            streams.add(stream)
    require(len(contexts) == 1 and len(streams) == workers, "unexpected contexts or workers")
    counts = {n: len(events) for n, events in sorted(by_order.items())}
    require(sum(counts.values()) == expected > 0, "incomplete factor trace")
    windows = {}
    for us in (5, 10, 25, 50, 100):
        peers = Counter()
        for events in by_order.values():
            events.sort()
            times = [t for t, _ in events]
            for t, stream in events:
                lo = bisect_left(times, t - us * 1000)
                hi = bisect_right(times, t + us * 1000)
                peers[len({s for _, s in events[lo:hi] if s != stream})] += 1
        windows[us] = {k: sum(v for n, v in peers.items() if n >= k) for k in (1, 3, 7, 10)}
    return {
        "factors": expected,
        "workers": workers,
        "rank_counts": counts,
        "possible_peers": windows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["wide", "long"])
    parser.add_argument("trace", type=Path, help="Single-process Nsight SQLite export")
    parser.add_argument("output", type=Path, help="Corresponding solver output directory")
    args = parser.parse_args()
    ref = json.loads((HERE / "results/pivots-suites.json").read_bytes())[args.suite]
    workers = ref["workers"]
    cases = [{"id": "pulse"}] + [{"id": f"pair-{i:02d}"} for i in range(1, workers)]
    records = list(read_cases(args.output, cases, workers, "cuda"))
    require(
        [response_hash(r) for r in records] == ref["fair"]["current_cuda"]["response_sha256"],
        "unverified trace responses",
    )
    expected = sum(r["gpu"]["reduced_factorizations"] for r in records)
    with closing(sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        print(json.dumps(analyze(db, workers, expected), indent=2))


if __name__ == "__main__":
    main()
