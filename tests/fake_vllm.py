"""Stands in for the `vllm` command so process handling is testable without a GPU."""

import asyncio
import json
import os
import sys
import time

import aiohttp
from aiohttp import web


def opt(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


async def bench():
    rows = [json.loads(x) for x in open(opt("--dataset-path"))][: int(opt("--num-prompts"))]
    mult = float(opt("--timed-trace-sec-multiplier", 1))
    limit = int(opt("--max-concurrency", 0))
    sem = asyncio.Semaphore(limit or len(rows))
    out = [None] * len(rows)

    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
        async def one(k, row):
            async with sem:
                st, first = time.perf_counter(), 0.0
                body = {"prompt": [1] * row["input_length"], "max_tokens": row["output_length"]}
                async with session.post(opt("--base-url") + "/v1/completions", json=body) as r:
                    async for _ in r.content.iter_any():
                        first = first or time.perf_counter() - st
                out[k] = (st, first, time.perf_counter() - st)

        begin, tasks = time.perf_counter(), []
        for k, row in enumerate(rows):
            if "--no-self-timed" not in sys.argv:
                await asyncio.sleep(max(0, begin + row["timestamp"] * mult - time.perf_counter()))
            tasks.append(asyncio.create_task(one(k, row)))
        await asyncio.gather(*tasks)
    n = len(rows)
    result = {"duration": time.perf_counter() - begin, "completed": n, "failed": 0,
              "start_times": [x[0] for x in out], "ttfts": [x[1] for x in out],
              "latencies": [x[2] for x in out], "input_lens": [r["input_length"] for r in rows],
              "output_lens": [r["output_length"] for r in rows], "errors": [""] * n,
              "itls": [[0.01]] * n}
    with open(os.path.join(opt("--result-dir"), opt("--result-filename")), "w") as f:
        json.dump(result, f)


if sys.argv[1] == "--version":
    print("INFO some unrelated line\n0.35.0")
elif sys.argv[1] == "serve":
    assert os.environ["VLLM_SERVER_DEV_MODE"] == "1"
    from benchgap.mock_server import MockServer
    web.run_app(MockServer(100, sys.argv[2]).app(), host=opt("--host"), port=int(opt("--port")),
                print=None)
else:
    if os.environ.get("FAKE_BENCH_CRASH"):
        sys.exit("boom")
    asyncio.run(bench())
