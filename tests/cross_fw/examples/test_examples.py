# Copyright (c) 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from tests.cross_fw.shared.case_collection import skip_if_backend_not_selected
from tests.cross_fw.shared.command import Command
from tests.cross_fw.shared.helpers import get_python_executable_with_venv
from tests.cross_fw.shared.json import load_json
from tests.cross_fw.shared.paths import PROJECT_ROOT
from tests.cross_fw.shared.paths import TEST_ROOT

EXAMPLE_TEST_ROOT = TEST_ROOT / "cross_fw" / "examples"
EXAMPLE_SCOPE_PATH = EXAMPLE_TEST_ROOT / "example_scope.json"

ACCURACY_TOLERANCE = 0.002
PERFORMANCE_RELATIVE_TOLERANCE = 0.05
MODEL_SIZE_RELATIVE_TOLERANCE = 0.05

ACCURACY_METRICS = "accuracy_metrics"
ACCURACY_METRICS_AFTER_TRAINING = "accuracy_metrics_after_training"
MODEL_SIZE_METRICS = "model_size_metrics"
PERFORMANCE_METRICS = "performance_metrics"

NUM_RETRY_ON_CONNECTION_ERROR = 2
RETRY_TIMEOUT = 60


def _uv_pip(venv_path: Path, command: str, *args: str | Path) -> None:
    subprocess.run(["uv", "pip", command, "--python", venv_path, *args], check=True, cwd=PROJECT_ROOT)


def _create_example_venv(tmp_path: Path) -> Path:
    venv_path = tmp_path / "venv"
    subprocess.run(["uv", "venv", "--python", sys.executable, "--allow-existing", venv_path], check=True)
    _uv_pip(venv_path, "install", "wheel", "setuptools", "-e", PROJECT_ROOT)
    return venv_path


def example_test_cases():
    example_scope = load_json(EXAMPLE_SCOPE_PATH)
    for example_name, example_params in example_scope.items():
        marks = []
        if example_params.get("device") == "cuda":
            marks.append(pytest.mark.cuda)
        if example_params.get("skip"):
            marks.append(pytest.mark.skip(reason=example_params.get("skip")))
        if example_params.get("xfail"):
            marks.append(pytest.mark.xfail(reason=example_params.get("xfail")))
        yield pytest.param(example_name, example_params, id=example_name, marks=marks)


def _is_connection_error(txt: str) -> bool:
    error_list = [
        "ReadTimeoutError",
        "HTTPError",
        "URL fetch failure",
    ]
    for line in txt.split()[::-1]:
        if any(e in line for e in error_list):
            print("-------------------------------")
            print(f"Detect connection error: {line}")
            return True
    return False


@pytest.mark.parametrize("example_name, example_params", example_test_cases())
def test_examples(
    tmp_path: Path,
    example_name: str,
    example_params: dict[str, Any],
    backends_list: list[str],
    is_check_performance: bool,
    ov_version_override: str | None,
    reuse_venv: bool,
) -> None:
    print("\n" + "-" * 64)
    print(f"Example name: {example_name}")
    python_version = sys.version_info
    example_python_version = tuple(example_params.get("python_version", python_version))
    if python_version < example_python_version:
        pytest.skip(f"The test is skipped because python >= {example_python_version} is required.")
    backend = example_params["backend"]
    device = example_params.get("device")
    skip_if_backend_not_selected(backend, backends_list)
    requirements = PROJECT_ROOT / example_params["requirements"]
    if reuse_venv:
        tmp_path = requirements.parent
    venv_path = _create_example_venv(tmp_path)
    _uv_pip(venv_path, "install", "-r", requirements)

    extra_requirements = example_params.get("extra_requirements")
    if extra_requirements:
        _uv_pip(venv_path, "install", "-r", PROJECT_ROOT / extra_requirements, "--no-build-isolation")

    if ov_version_override is not None:
        _uv_pip(venv_path, "install", *shlex.split(ov_version_override))
        if "whowhatbench" in requirements.read_text(encoding="utf-8"):
            _uv_pip(venv_path, "uninstall", "openvino-genai", "openvino_tokenizers")
            _uv_pip(
                venv_path,
                "install",
                "--prerelease=allow",
                "--extra-index-url",
                "https://storage.openvinotoolkit.org/simple/wheels/nightly",
                "whowhatbench@git+https://github.com/openvinotoolkit/openvino.genai.git#subdirectory=tools/who_what_benchmark",
            )

    _uv_pip(venv_path, "list")

    env = os.environ.copy()
    example_dir = requirements.parent
    env["PYTHONPATH"] = (
        f"{PROJECT_ROOT}{os.pathsep}{example_dir}"  # need this to be able to import from tests.* in run_example.py
    )
    env["ONEDNN_MAX_CPU_ISA"] = "AVX2"  # Set ISA to AVX2 to get CPU independent results
    env["OV_CPU_MAX_ISA"] = "AVX2"
    env["YOLO_VERBOSE"] = "False"  # Set ultralytics to quiet mode

    if device != "cuda":
        env["CUDA_VISIBLE_DEVICES"] = ""  # Disable GPU
    elif "CUDA_VISIBLE_DEVICES" in example_params:
        env["CUDA_VISIBLE_DEVICES"] = example_params["CUDA_VISIBLE_DEVICES"]

    metrics_file_path = tmp_path / "metrics.json"
    python_executable_with_venv = get_python_executable_with_venv(venv_path)
    run_example_py = EXAMPLE_TEST_ROOT / "run_example.py"
    run_cmd_line = f"{python_executable_with_venv} {run_example_py} --name {example_name} --output {metrics_file_path}"

    retry_count = 0
    while True:
        cmd = Command(run_cmd_line, cwd=example_dir, env=env)
        try:
            ret = cmd.run()
            if ret == 0:
                break
        except Exception as e:
            if retry_count >= NUM_RETRY_ON_CONNECTION_ERROR or not _is_connection_error(str(e)):
                raise e
        retry_count += 1
        print(f"Retry {retry_count} after {RETRY_TIMEOUT} seconds")
        time.sleep(RETRY_TIMEOUT)

    measured_metrics = load_json(metrics_file_path)
    print(measured_metrics)
    for name, value in example_params[ACCURACY_METRICS].items():
        assert measured_metrics[name] == pytest.approx(
            value, abs=example_params.get("accuracy_tolerance", ACCURACY_TOLERANCE)
        ), f"metric {name}: {measured_metrics[name]} != {value}"

    if ACCURACY_METRICS_AFTER_TRAINING in example_params:
        for name, value in example_params[ACCURACY_METRICS_AFTER_TRAINING].items():
            assert measured_metrics[name] == pytest.approx(
                value, abs=example_params.get("accuracy_tolerance_after_training", ACCURACY_TOLERANCE)
            ), f"metric {name}: {measured_metrics[name]} != {value}"

    if MODEL_SIZE_METRICS in example_params:
        for name, value in example_params[MODEL_SIZE_METRICS].items():
            assert measured_metrics[name] == pytest.approx(value, rel=MODEL_SIZE_RELATIVE_TOLERANCE)

    if is_check_performance and PERFORMANCE_METRICS in example_params:
        for name, value in example_params[PERFORMANCE_METRICS].items():
            assert measured_metrics[name] == pytest.approx(value, rel=PERFORMANCE_RELATIVE_TOLERANCE)
