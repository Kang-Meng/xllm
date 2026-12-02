# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Extension/runtime registration contracts for the embedded interpreter.

Both properties are checked against a real ``xllm_export`` build:

* importing the extension into a live interpreter must not abort it, and
* the import must publish the ``xllm_runtime`` module the Python model
  executor uses to reach the native collectives.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_RUNTIME_SYMBOLS = (
    "AttentionMetadataView",
    "ExpandedDecodeMetadataView",
    "InputBatchMetadataView",
    "LayerLoadSynchronizer",
    "tp_all_reduce",
    "tp_all_gather",
    "tp_all_to_all",
    "dp_all_gather",
    "moe_tp_all_reduce",
    "moe_ep_all_reduce",
    "moe_ep_comm_name",
    "moe_ep_rank",
    "eplb_batch_isend_irecv",
    "eplb_wait_batch_isend_irecv",
)


def _export_path() -> Path:
    value = os.environ.get("XLLM_EXPORT_PATH")
    if not value:
        pytest.skip("set XLLM_EXPORT_PATH to the built xllm_export extension")
    artifact = Path(value).resolve()
    assert artifact.is_file(), f"built extension does not exist: {artifact}"
    return artifact


def test_import_does_not_abort_and_registers_xllm_runtime(tmp_path: Path) -> None:
    artifact = _export_path()
    symbols = ", ".join(repr(name) for name in _RUNTIME_SYMBOLS)
    script = f"""
import atexit
import importlib.util
import sys

import torch

spec = importlib.util.spec_from_file_location("xllm_export", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules["xllm_export"] = module
spec.loader.exec_module(module)

import xllm_runtime

for name in ({symbols},):
    assert hasattr(xllm_runtime, name), name

# Without an owning PyCausalLM the native collectives must report that they did
# not run, so Python can fall back to its own process group instead of consuming
# a result that was never produced.
value = torch.arange(4, dtype=torch.float32)
assert xllm_runtime.tp_all_reduce(value) is None
assert xllm_runtime.tp_all_gather(value, 0) is None
assert xllm_runtime.tp_all_to_all(value, 1) is None
assert xllm_runtime.dp_all_gather(value, [4]) is None
assert xllm_runtime.moe_tp_all_reduce(value) is None
assert xllm_runtime.moe_ep_all_reduce(value) is None

options = module.Options()
assert options.model_impl == "native"
options.model_impl = "python"
assert options.model_impl == "python"
options.model_impl = "python_v2"
assert options.model_impl == "python_v2"
assert "xllm_weight_loader" not in sys.modules
# DiT worker-only bindings must stay lazy when importing the extension.
assert "xllm_dit_runtime" not in sys.modules

if hasattr(module, "_shutdown_python_host"):
    assert hasattr(module.LLMMaster, "_shutdown")
    assert hasattr(module.VLMMaster, "_shutdown")
    module._arm_shutdown_deadline()
    # An empty ATB cache exercises the real native exit callback without a device.
    module._shutdown_python_host()
atexit.register(lambda: print("python-finalizer-completed", flush=True))
sys.exit(int(sys.argv[2]))
"""
    for exit_code in (0, 7):
        result = subprocess.run(
            [sys.executable, "-c", script, str(artifact), str(exit_code)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == exit_code, result.stdout + result.stderr
        assert "python-finalizer-completed" in result.stdout
