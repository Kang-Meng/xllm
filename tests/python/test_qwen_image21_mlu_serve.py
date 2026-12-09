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

"""Test Qwen-Image-2.1 text-to-image generation against a running single-MLU server.

The default regression test generates one 2048x2048 image in two denoising steps.
Set XLLM_QWEN_IMAGE21_URL to the running service to execute it.
To inspect full generations, run from the repository root:

    python tests/python/test_qwen_image21_mlu_serve.py --url http://127.0.0.1:18675 \\
        --steps 40 --output-dir /tmp/qwen-image21 -v
"""

import argparse
import base64
import io
import json
import os
import sys
import unittest
from pathlib import Path
from urllib.request import Request, urlopen


class QwenImage21ServingTest(unittest.TestCase):
    url = os.environ.get("XLLM_QWEN_IMAGE21_URL", "")
    size = 2048
    steps = 2
    output_dir: Path | None = None

    def generate(self, prompt: str) -> bytes:
        from PIL import Image

        body = {
            "model": "Qwen-Image-2.1",
            "input": {"prompt": prompt},
            "parameters": {
                "size": f"{self.size}*{self.size}",
                "num_inference_steps": self.steps,
                "true_cfg_scale": 1.0,
                "seed": 42,
            },
        }
        endpoint = self.url.rstrip("/") + "/v1/image/generation"
        request = Request(endpoint, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=600) as response:
            result = json.load(response)["output"]["results"][0]
        self.assertEqual((result["width"], result["height"], int(result["seed"])), (self.size, self.size, 42))
        data = base64.b64decode(result["image"], validate=True)
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            self.assertEqual((image.format, image.mode, image.size), ("PNG", "RGBA", (self.size, self.size)))
            self.assertTrue(any(low < high for low, high in image.convert("RGB").getextrema()))
        return data

    def test_text_to_image(self) -> None:
        if not self.url:
            self.skipTest("set XLLM_QWEN_IMAGE21_URL to a running Qwen-Image-2.1 server")
        image = self.generate("A red ceramic teapot on a wooden table, studio photograph")
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            (self.output_dir / "generated.png").write_bytes(image)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=QwenImage21ServingTest.url, help="server base URL (or XLLM_QWEN_IMAGE21_URL)")
    parser.add_argument(
        "--size", type=int, default=QwenImage21ServingTest.size, help="square image width and height in pixels"
    )
    parser.add_argument("--steps", type=int, default=QwenImage21ServingTest.steps, help="denoising steps per request")
    parser.add_argument("--output-dir", type=Path, help="save generated.png in this directory")
    args, unittest_args = parser.parse_known_args()
    if args.size < 32 or args.size > 32768 or args.size % 32:
        parser.error("--size must be a multiple of 32 between 32 and 32768")
    if args.steps < 2:
        parser.error("--steps must be at least 2")
    QwenImage21ServingTest.url = args.url
    QwenImage21ServingTest.size = args.size
    QwenImage21ServingTest.steps = args.steps
    QwenImage21ServingTest.output_dir = args.output_dir
    unittest.main(argv=[sys.argv[0], *unittest_args])
