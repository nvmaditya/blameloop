"""Run independent per-item work on a thread pool, results in input order.

The per-item work in every phase is a few LLM calls that wait on the network.
With a hosted model (Claude) a sequential run of thousands of calls takes
hours; ``llm.workers`` threads overlap the waits. Results come back in input
order, so records, summaries and manifests are the same whatever the worker
count. The cache, the ledger, the embedding cache and the budget are all
thread-safe (each guards its state with a lock).

``workers=1`` runs everything in the calling thread, exactly as before.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")

logger = logging.getLogger(__name__)


def ordered_map(
    fn: Callable[[T], R],
    items: Iterable[T],
    workers: int = 1,
    *,
    label: str | None = None,
    every: int = 10,
) -> list[R]:
    """``[fn(x) for x in items]``, with up to ``workers`` calls at once.

    The first exception is raised as soon as it happens (after the calls
    already running finish); calls not yet started are cancelled. ``label`` logs progress
    every ``every`` finished items.
    """
    todo = list(items)
    total = len(todo)
    done = 0
    lock = threading.Lock()

    def run(item: T) -> R:
        nonlocal done
        out = fn(item)
        if label is not None:
            with lock:
                done += 1
                n = done
            if n % every == 0 or n == total:
                logger.info("%s: %d/%d done", label, n, total)
        return out

    if workers <= 1 or total <= 1:
        return [run(item) for item in todo]
    with ThreadPoolExecutor(max_workers=min(workers, total)) as pool:
        futures = [pool.submit(run, item) for item in todo]
        try:
            # Return as soon as any call fails, so the calls not yet started are
            # cancelled at once (a failed paid run stops spending).
            done_set, _ = wait(futures, return_when=FIRST_EXCEPTION)
            for f in futures:
                if f in done_set and f.exception() is not None:
                    raise f.exception()  # type: ignore[misc]
            return [f.result() for f in futures]
        except BaseException:
            for f in futures:
                f.cancel()
            raise
