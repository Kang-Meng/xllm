#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License").
"""Replay a greedy completion after HBM eviction on an isolated xLLM endpoint."""

import argparse
import json
import math
import re
from collections.abc import Iterable
from pathlib import Path

import requests


def _metric(metrics: str, name: str) -> float:
    match = re.search(rf"^{name} ([\d.eE+-]+)$", metrics, re.MULTILINE)
    if match is None:
        raise ValueError(f"Missing serving metric {name}")
    return float(match.group(1))


def _host_kv_usable_blocks(lines: Iterable[str]) -> int:
    expected = {
        "component": "scheduler",
        "tier": "host",
        "event": "blocks",
        "dp_rank": "0",
        "block_type": "kv",
    }
    for line in lines:
        _, marker, record = line.partition("[KVCacheInit]")
        if not marker:
            continue
        fields = dict(field.split("=", 1) for field in record.split() if "=" in field)
        if not all(fields.get(key) == value for key, value in expected.items()):
            continue
        usable_blocks = fields.get("usable_blocks", "")
        if not usable_blocks.isdecimal() or int(usable_blocks) <= 0:
            raise AssertionError(f"Invalid Host KV usable_blocks for Store eviction: {usable_blocks!r}")
        return int(usable_blocks)
    raise AssertionError("Missing Host KV block counts for DP 0 in [KVCacheInit] logs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=["device", "host", "store"], required=True)
    parser.add_argument("--rank-log", required=True, type=Path, help="Rank zero VLOG(1) output")
    parser.add_argument("--completion-template", help="Optional preformatted completion prompt with a {prompt} field")
    parser.add_argument("--block-size", type=int, default=128)
    args = parser.parse_args()
    session = requests.Session()
    session.trust_env = False

    def metrics() -> str:
        response = session.get(f"{args.endpoint}/brpc_metrics", timeout=15)
        response.raise_for_status()
        return response.text

    def complete(marker: str, max_tokens: int) -> dict:
        # Distinct early tokens keep eviction traffic independent of the seed.
        prompt = marker + "\n" + " blue" * 2048 + "\n请照抄城市名“济南”，只输出这两个字。"
        body = {"model": args.model, "temperature": 0, "max_tokens": max_tokens}
        if args.completion_template:
            route = "completions"
            body.update(prompt=args.completion_template.format(prompt=prompt), logprobs=1)
        else:
            route = "chat/completions"
            body.update(
                messages=[{"role": "user", "content": prompt}],
                chat_template_kwargs={"enable_thinking": False},
                logprobs=True,
            )
        response = session.post(f"{args.endpoint}/v1/{route}", json=body, timeout=180)
        response.raise_for_status()
        return response.json()

    def result(reply: dict) -> tuple[str, list[int]]:
        choice = reply["choices"][0]
        if args.completion_template:
            return choice["text"], choice["logprobs"]["token_ids"]
        return choice["message"]["content"], [entry["token_id"] for entry in choice["logprobs"]["content"]]

    seed = complete("seed", 16)
    seed_text, seed_ids = result(seed)
    if seed_text.strip() != "济南" or not seed_ids:
        raise AssertionError(f"Unexpected cold completion: {seed_text!r}, {seed_ids}")
    snapshot = metrics()
    has_host = any(
        'memory_type="host"' in line
        for line in snapshot.splitlines()
        if line.startswith("kv_cache_pool_occupied_resources{")
    )
    if has_host != (args.mode != "device"):
        raise AssertionError(f"Host pool present={has_host} in {args.mode} mode")
    stored = _metric(snapshot, "store_prefetch_worker_requested_blocks_total")
    if (stored > 0) != (args.mode == "store"):
        raise AssertionError(f"Store requested blocks={stored} in {args.mode} mode")
    seed_tokens = seed["usage"]["prompt_tokens"]
    blocks_per_request = (seed_tokens - 1) // args.block_size
    # On this isolated endpoint the device gauge excludes evictable prefix blocks.
    capacity = sum(
        _metric(snapshot, name) for name in ("num_free_blocks", "num_used_blocks", "num_blocks_in_prefix_cache")
    )
    if args.mode == "store":
        with args.rank_log.open(errors="replace") as log:
            host_blocks = _host_kv_usable_blocks(log)
        capacity = max(capacity, host_blocks)
    if blocks_per_request < 1 or capacity < blocks_per_request:
        raise AssertionError(f"Invalid cache capacity {capacity} for {seed_tokens} tokens")
    pressure_count = math.ceil(capacity / blocks_per_request) + 1
    for index in range(pressure_count):
        complete(f"evict{index}", 1)
    before_read = _metric(metrics(), "store_prefetch_worker_read_bytes_total")
    with args.rank_log.open("rb") as log:
        log.seek(0, 2)
        replay = complete("seed", 16)
        load = b"[HostCache][LoadHash]" in log.read()
    read_bytes = _metric(metrics(), "store_prefetch_worker_read_bytes_total") - before_read
    if (read_bytes > 0) != (args.mode == "store"):
        raise AssertionError(f"Replay read {read_bytes} Store bytes in {args.mode} mode")
    cached = replay["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
    if (cached >= args.block_size) != has_host or load != has_host:
        raise AssertionError(f"Replay in {args.mode} reported cached_tokens={cached}, H2D={load}")
    if result(replay) != (seed_text, seed_ids):
        raise AssertionError(f"Cold {result(seed)} differs from replay {result(replay)}")
    print(
        json.dumps(
            {
                "mode": args.mode,
                "model": args.model,
                "pressure_requests": pressure_count,
                "prompt_tokens": seed_tokens,
                "cached_tokens": cached,
                "h2d": load,
                "store_requested_units": stored,
                "store_read_bytes": read_bytes,
                "text": seed_text,
                "token_ids": seed_ids,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
