"""HTTP server that looks like vLLM but has an exactly known capacity.

One worker takes a fixed 1/service_rate seconds per request, first come first
served. It lets the real `vllm bench serve` client and the search be tested end to end.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

from aiohttp import web


def known_limit(service_rate: float, n: int, target_s: float) -> float:
    """Highest evenly spaced rate whose p99 TTFT stays under the target.

    Above service_rate the k-th request waits k * (service - gap), so a finite
    run tolerates a slight overload.
    """
    service = 1 / service_rate
    if service >= target_s:
        raise ValueError("service time alone already misses the target")
    return 1 / (service - (target_s - service) / (0.99 * (n - 1)))


class MockServer:
    def __init__(self, service_rate: float, model: str):
        self.service, self.model = 1 / service_rate, model
        self.free_at = 0.0
        self.waiting = self.running = 0
        self.queue_sum = self.prompt_tokens = 0.0
        self.count = 0
        self.ttfts: list[float] = []

    async def completions(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        now = time.perf_counter()
        begin = max(now, self.free_at)
        self.free_at = first = begin + self.service
        self.waiting += 1
        try:
            await asyncio.sleep(max(0.0, begin - time.perf_counter()))
        finally:
            self.waiting -= 1
        self.running += 1
        try:
            await asyncio.sleep(max(0.0, first - time.perf_counter()))
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            prompt = body["prompt"]
            n_out = int(body.get("max_tokens", 1))

            async def send(obj) -> None:
                await resp.write(f"data: {json.dumps(obj)}\n\n".encode())

            for _ in range(min(n_out, 2)):
                await send({"choices": [{"index": 0, "text": "x"}]})
            await send({"choices": [], "usage": {"prompt_tokens": len(prompt),
                                                 "completion_tokens": n_out}})
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
        finally:
            self.running -= 1
        self.queue_sum += begin - now
        self.ttfts.append(first - now)
        self.prompt_tokens += len(prompt)
        self.count += 1
        return resp

    async def metrics(self, _: web.Request) -> web.Response:
        rows = {
            "vllm:num_requests_running": self.running,
            "vllm:num_requests_waiting": self.waiting,
            "vllm:kv_cache_usage_perc": 0.0,
            "vllm:prefix_cache_queries_total": self.prompt_tokens,
            "vllm:prefix_cache_hits_total": 0,
            "vllm:num_preemptions_total": 0,
            "vllm:request_queue_time_seconds_sum": self.queue_sum,
            "vllm:request_queue_time_seconds_count": self.count,
        }
        text = "".join(f'{k}{{engine="0",model_name="{self.model}"}} {v}\n'
                       for k, v in rows.items())
        for le in ("0.25", "0.5", "1.0", "2.5", "+Inf"):
            below = sum(t <= float(le) for t in self.ttfts)
            text += f'vllm:time_to_first_token_seconds_bucket{{engine="0",le="{le}"}} {below}\n'
        return web.Response(text=text)

    def app(self) -> web.Application:
        async def ok(_):
            return web.json_response({"success": True})

        async def models(_):
            return web.json_response({"data": [{"id": self.model, "root": self.model}]})

        app = web.Application(client_max_size=64 * 2**20)
        app.add_routes([web.post("/v1/completions", self.completions),
                        web.get("/metrics", self.metrics), web.get("/health", ok),
                        web.get("/v1/models", models), web.post("/reset_prefix_cache", ok)])
        return app


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--service-rate", type=float, default=20.0)
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    a = p.parse_args(argv)
    web.run_app(MockServer(a.service_rate, a.model).app(), host="127.0.0.1", port=a.port,
                print=None)


if __name__ == "__main__":
    main()
