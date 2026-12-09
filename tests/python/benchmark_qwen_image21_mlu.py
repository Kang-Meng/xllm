# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Measure single-node Qwen-Image-2.1 offline text-to-image throughput with one replica per MLU.

Run from the repository root in an environment with the matching xllm build:

    MLU_VISIBLE_DEVICES=1,2 torchrun --standalone --nproc-per-node=2 \\
        tests/python/benchmark_qwen_image21_mlu.py --model /path/to/Qwen-Image-2.1 \\
        --requests 8 --size 2048 --steps 40 --report /tmp/qwen-2mlu.json

For a baseline use one visible device and --nproc-per-node=1 with the same
requests, size and steps.
The timed interval includes generation, PNG encoding and in-memory validation.
"""

import argparse
import io
import json
import os
import time
from datetime import timedelta
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--requests", type=int, default=8, help="total measured images across all replicas")
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--report", type=Path, help="write aggregate metrics as JSON")
    args = parser.parse_args()

    rank = int(os.environ["LOCAL_RANK"])
    replicas = int(os.environ["WORLD_SIZE"])
    devices = [s.strip() for s in os.environ.get("MLU_VISIBLE_DEVICES", "").split(",")]
    if (
        replicas != int(os.environ["LOCAL_WORLD_SIZE"])
        or len(devices) != replicas
        or not all(s.isdecimal() for s in devices)
        or len({int(s) for s in devices}) != replicas
    ):
        parser.error("select one distinct MLU per local torchrun process in MLU_VISIBLE_DEVICES")
    if args.requests < replicas or args.steps < 2 or not 32 <= args.size <= 32768 or args.size % 32:
        parser.error("need at least one request per MLU, >=2 steps and a size divisible by 32 in [32, 32768]")
    os.environ["MLU_VISIBLE_DEVICES"] = devices[rank]

    import torch.distributed as dist
    import torch_mlu  # noqa: F401
    from PIL import Image

    from xllm import DiT

    dist.init_process_group("gloo", timeout=timedelta(minutes=30))
    try:
        engine = DiT(args.model)
        prompt = "A red ceramic teapot on a wooden table, studio photograph"

        def generate(seed: int) -> None:
            data = engine.generate(
                prompt, width=args.size, height=args.size, num_inference_steps=args.steps, seed=seed
            ).image
            with Image.open(io.BytesIO(data)) as image:
                if image.format != "PNG" or image.size != (args.size, args.size):
                    raise ValueError(f"Unexpected output on MLU {devices[rank]}: {image.format} {image.size}")
                if not any(low < high for low, high in image.convert("RGB").getextrema()):
                    raise ValueError(f"Empty image on MLU {devices[rank]}")

        generate(0)
        dist.barrier()
        indices = range(rank, args.requests, replicas)
        start = time.perf_counter()
        for index in indices:
            generate(42 + index)
        end = time.perf_counter()
        samples = [None] * replicas
        dist.all_gather_object(samples, (start, end, len(indices)))
        if rank == 0:
            seconds = max(stop for _, stop, _ in samples) - min(begin for begin, _, _ in samples)
            counts = [count for _, _, count in samples]
            report = dict(
                model=args.model,
                mode="generate",
                devices=devices,
                size=args.size,
                steps=args.steps,
                seed_start=42,
                warmups_per_replica=1,
                requests=sum(counts),
                images_per_replica=counts,
                elapsed_seconds=seconds,
                images_per_second=sum(counts) / seconds,
            )
            result = json.dumps(report, indent=2)
            if args.report:
                args.report.write_text(result + "\n", encoding="utf-8")
            print(result, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
