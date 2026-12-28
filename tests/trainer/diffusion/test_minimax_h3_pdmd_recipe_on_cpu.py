# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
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
"""Compose the H3 recipe exactly as a Ray driver receives it."""

import os
import subprocess
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from verl.utils.misc.config import omega_conf_to_dataclass

from verl_omni.utils.config import validate_config


@pytest.mark.parametrize("extra,steps", [({}, 8), ({"INFER_STEPS": "4"}, 4)])
def test_recipe_uses_a_full_deterministic_trajectory(tmp_path, extra, steps):
    root = Path(__file__).resolve().parents[3]
    launcher = root / "examples/pdmd_trainer/minimax_h3/run_minimax_h3_t2va_lora.sh"
    python = tmp_path / "python3"
    python.write_text('#!/usr/bin/env bash\nprintf "%s\\0" "$@"\n')
    python.chmod(0o755)
    env = {"HOME": str(tmp_path), "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", **extra}
    overrides = ["+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.trust_remote_code=True"] if extra else []
    argv = subprocess.check_output(["bash", str(launcher), *overrides], env=env).decode().rstrip("\0").split("\0")
    assert argv[:2] == ["-m", "verl_omni.trainer.main_diffusion_v1"]
    with initialize_config_dir(config_dir=str(root / "verl_omni/trainer/config"), version_base=None):
        config = compose(config_name="diffusion_trainer", overrides=argv[2:])
    validate_config(config)
    rollout = omega_conf_to_dataclass(config.actor_rollout_ref.rollout)
    assert rollout.algo.sde_window_size == steps and not rollout.calculate_log_probs
    assert bool(rollout.engine_kwargs.get("vllm_omni", {}).get("trust_remote_code", False)) == bool(overrides)
    assert config.algorithm.distillation_method == "pdmd"
    assert config.trainer.nnodes * config.trainer.n_gpus_per_node == config.data.train_batch_size == 16
    assert config.actor_rollout_ref.rollout.pipeline.num_inference_steps == steps
    assert config.actor_rollout_ref.rollout.algo.sde_window_range == [0, steps]
    assert config.actor_rollout_ref.rollout.algo.noise_level == 0.0
    assert config.actor_rollout_ref.actor.optim.lr == 5e-5
