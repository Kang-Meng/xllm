# Copyright 2026 The xLLM Authors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Wheel distribution metadata tests."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

from setuptools import Distribution

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load_setup_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("xllm_setup", os.path.join(_REPO_ROOT, "setup.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WheelMetadataTest(unittest.TestCase):
    def test_wheel_name_refreshes_cached_metadata(self) -> None:
        setup_module = _load_setup_module()
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            mock.patch.object(setup_module, "get_torch_version", return_value="2.10.0"),
        ):
            distribution = Distribution(
                {
                    "name": "xllm",
                    "version": "0.11.0",
                    "packages": [],
                    "cmdclass": {"bdist_wheel": setup_module.BuildDistWheel},
                }
            )
            distribution.script_name = os.path.join(_REPO_ROOT, "setup.py")
            distribution.command_options = {
                "egg_info": {"egg_base": ("test", temp_dir)},
                "bdist_wheel": {"device": ("test", "mlu")},
            }

            distribution.get_command_obj("egg_info").ensure_finalized()
            distribution.run_command("egg_info")
            distribution.get_command_obj("bdist_wheel").ensure_finalized()
            distribution.run_command("egg_info")

            egg_info = distribution.get_command_obj("egg_info")
            with open(os.path.join(egg_info.egg_info, "PKG-INFO"), encoding="utf-8") as metadata:
                self.assertIn("Name: xllm_mlu_torch2.10.0\n", metadata.read())

    def test_python_v2_stages_only_selected_platform_and_cleans_stale_output(self) -> None:
        setup_module = _load_setup_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source" / "xllm" / "python_v2"
            platforms = source / "platforms"
            (platforms / "npu").mkdir(parents=True)
            (platforms / "musa").mkdir()
            (platforms / "__init__.py").write_text("")
            (platforms / "npu" / "runtime.py").write_text("# npu")
            (platforms / "musa" / "runtime.py").write_text("# musa")
            (source / "runtime.py").write_text("# shared contract")
            (source / "bridge.py").write_text("# cpp bridge")
            (source / "__pycache__").mkdir()
            (source / "__pycache__" / "stale.pyc").write_bytes(b"stale")
            destination = root / "wheel"
            setup_module._stage_python_v2_package(str(root / "source"), str(destination), "npu")
            package = destination / "python_v2"
            self.assertTrue((package / "runtime.py").is_file())
            self.assertTrue((package / "bridge.py").is_file())
            self.assertTrue((package / "platforms" / "npu" / "runtime.py").is_file())
            self.assertFalse((package / "platforms" / "musa").exists())
            self.assertFalse((package / "__pycache__").exists())
            setup_module._stage_python_v2_package(str(root / "source"), str(destination), "musa")
            self.assertFalse((package / "platforms" / "npu").exists())
            self.assertTrue((package / "platforms" / "musa" / "runtime.py").is_file())
            setup_module._stage_python_v2_package(str(root / "source"), str(destination), "cuda")
            self.assertFalse(package.exists())

    def test_install_does_not_request_the_release_pack(self) -> None:
        setup_module = _load_setup_module()
        distribution = Distribution({"name": "xllm", "version": "0.11.0"})

        distribution.commands = ["install"]
        self.assertFalse(setup_module._release_pack_requested(distribution))

        distribution.commands = ["bdist_wheel"]
        self.assertTrue(setup_module._release_pack_requested(distribution))

        distribution.commands = ["install", "bdist_wheel"]
        self.assertTrue(setup_module._release_pack_requested(distribution))


if __name__ == "__main__":
    unittest.main()
