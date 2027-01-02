"""Load test of the running service. Writes reports/api_load.json.

Each simulated user sends one request, waits for the answer and sends the next at once. The
questions are random DEV questions; no labels are loaded. Times are measured by the client.
Refuses to run on battery. Close other apps first.
"""

import argparse
import http.client
import json
import os
import random
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse

import numpy as np
from measure_latency import on_mains_power

from finrank.data import load_queries
from finrank.runs import ROOT, git_state
from finrank.systems import machine

USERS = (1, 5, 10)
SECONDS = {"DenseOn": 10, "DenseOn + reranker": 20}  # the slow mode needs longer for a p95
SEED = 0


def run_user(
    address: str, questions: list[str], rerank: bool, stop_at: float, times: list[float]
) -> None:
    connection = http.client.HTTPConnection(address, timeout=120)
    for question in questions:
        if time.perf_counter() >= stop_at:
            break
        body = json.dumps({"query": question, "rerank": rerank})
        start = time.perf_counter()
        connection.request("POST", "/search", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        response.read()
        if response.status != 200:
            raise RuntimeError(f"status {response.status}")
        times.append((time.perf_counter() - start) * 1000)
    connection.close()


def measure(address: str, questions: list[str], users: int, rerank: bool, seconds: float) -> dict:
    rng = random.Random(SEED)
    times: list[float] = []  # appending to a list is safe between threads
    start = time.perf_counter()
    threads = [
        threading.Thread(
            target=run_user,
            args=(address, rng.choices(questions, k=10_000), rerank, start + seconds, times),
        )
        for _ in range(users)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - start
    p50, p95 = np.percentile(times, [50, 95])
    return {
        "users": users,
        "requests": len(times),
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "requests_per_second": len(times) / elapsed,
    }


def container_facts(name: str) -> dict[str, str]:
    """Memory after the test, and the number of threads."""

    def docker(*command: str) -> str:
        return subprocess.check_output(["docker", *command], text=True).strip()

    return {
        "memory": docker("stats", "--no-stream", "--format", "{{.MemUsage}}", name).split(" /")[0],
        "threads": docker("exec", name, "printenv", "OMP_NUM_THREADS"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--where", default="uvicorn on this Mac", help="how the service runs")
    parser.add_argument("--container", help="Docker container, to save its settings and memory")
    args = parser.parse_args()
    if not on_mains_power():
        sys.exit("Plug the Mac in first.")
    address = urlparse(args.url).netloc
    questions = list(load_queries("dev").values())
    failures: list[Any] = []
    threading.excepthook = failures.append  # a failed request must not pass unnoticed
    before = os.getloadavg()
    results: dict[str, list[dict]] = {}
    for mode, seconds in SECONDS.items():
        rerank = mode != "DenseOn"
        measure(address, questions, 1, rerank, 2)  # warm-up, not counted
        results[mode] = []
        for users in USERS:
            row = measure(address, questions, users, rerank, seconds)
            results[mode].append(row)
            print(mode, row, flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} users failed: {failures[0].exc_value}")
    report = {
        "service": args.where,
        "container": container_facts(args.container) if args.container else None,
        "results": results,
        "seconds_per_level": SECONDS,
        "on_mains_power": on_mains_power(),
        "load_average_before": before,
        "machine": machine(),
        "seed": SEED,
    } | git_state()
    (ROOT / "reports" / "api_load.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
