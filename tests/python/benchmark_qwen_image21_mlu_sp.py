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

"""Benchmark one text-to-image request on one xLLM instance with DiT sequence parallelism.

Example (from the repository root, using a matching MLU build):
    MLU_VISIBLE_DEVICES=0,1 python tests/python/benchmark_qwen_image21_mlu_sp.py \\
        --model /data1/models/hf_models/Qwen/Qwen-Image-2.1 --sp-size 2 \\
        --output /tmp/qwen-sp2.png

Each invocation loads the model and generates exactly one image, without warmup.
Set XLLM_QWEN21_STAGE_TIMING=1 to log per-rank encoder, DiT and decoder
device-event times in milliseconds. Stage timing is off by default.
The end-to-end interval includes PNG validation and excludes the output file write.
"""

import argparse
import io
import json
import os
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sp-size", type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    devices = os.environ.get("MLU_VISIBLE_DEVICES", "").split(",")
    if len(devices) != args.sp_size or not all(device.strip().isdecimal() for device in devices):
        parser.error("set MLU_VISIBLE_DEVICES to exactly --sp-size MLU device indices")
    if len(set(map(int, devices))) != args.sp_size:
        parser.error("MLU_VISIBLE_DEVICES must contain distinct indices")

    import torch_mlu  # noqa: F401
    from PIL import Image

    from xllm import DiT

    engine = DiT(args.model, sp_size=args.sp_size)
    prompt = "A red ceramic teapot on a wooden table, studio photograph"
    begin = time.perf_counter()
    data = engine.generate(prompt, width=2048, height=2048, num_inference_steps=40, seed=42).image
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or image.size != (2048, 2048):
            raise ValueError(f"Unexpected output {image.format}, {image.size}")
        if not any(low < high for low, high in image.convert("RGB").getextrema()):
            raise ValueError("Empty generated image")
    elapsed = time.perf_counter() - begin
    args.output.write_bytes(data)
    result = {
        "sp_size": args.sp_size,
        "seed": 42,
        "size": [2048, 2048],
        "steps": 40,
        "requests": 1,
        "warmups": 0,
        "elapsed_seconds": elapsed,
        "images_per_minute": 60 / elapsed,
        "images_per_minute_per_card": 60 / (elapsed * args.sp_size),
    }
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
