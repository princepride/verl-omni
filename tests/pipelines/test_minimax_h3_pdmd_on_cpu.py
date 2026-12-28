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
"""H3 PDMD replay and optimizer sequencing on a small packed video/audio trajectory."""

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.pipelines.minimax_h3_flow_grpo.common import (
    configure_flow_scheduler,
    flatten_joint_latents,
    h3_sigma_schedules,
    sample_h3_transition,
)
from verl_omni.pipelines.minimax_h3_pdmd import MiniMaxH3PDMD, MiniMaxH3PipelinePDMD
from verl_omni.pipelines.minimax_h3_pdmd import diffusers_training_adapter as adapter
from verl_omni.pipelines.model_base import DiffusionModelBase, VllmOmniPipelineBase
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler
from verl_omni.workers.config.diffusion.actor import DiffusionLossConfig, FSDPDiffusionActorConfig
from verl_omni.workers.utils.losses import diffusion_loss


def test_pdmd_registers_both_h3_adapters():
    assert DiffusionModelBase.get_class_by_name("MiniMaxH3Pipeline", "pdmd") is MiniMaxH3PDMD
    assert VllmOmniPipelineBase.get_class("MiniMaxH3Pipeline", "pdmd") is MiniMaxH3PipelinePDMD


def test_eight_step_cps_replay_matches_h3_euler_including_the_clean_endpoint():
    generator = torch.Generator().manual_seed(42)
    for grid, width in zip(h3_sigma_schedules(8), (96, 32), strict=True):
        scheduler = FlowMatchSDEDiscreteScheduler()
        configure_flow_scheduler(scheduler, grid, "cpu")
        assert len(grid) == 9 and grid[-1] == 0
        state = torch.randn(1, 2, width, generator=generator)
        expected = state.clone()
        for i in range(8):
            velocity = torch.randn(state.shape, generator=generator)
            state, log_prob, _, std, _ = sample_h3_transition(
                scheduler, state, velocity, i, noise_level=0.0, sde_type="cps", generator=generator
            )
            expected += (grid[i] - grid[i + 1]) * velocity
            torch.testing.assert_close(state, expected, atol=3e-6, rtol=2e-6)
            assert not std.any() and not log_prob.any()


def _batch(schedulers, samples=1):
    video, audio = schedulers
    states = torch.stack(
        [
            flatten_joint_latents(torch.full((1, 1, 96), t), torch.full((1, 1, 32), s))
            for t, s in zip(video.sigmas, audio.sigmas, strict=True)
        ],
        dim=1,
    )
    data = TensorDict(
        {
            "all_latents": states[:, :-1],
            "all_next_latents": states[:, 1:],
            "all_timesteps": 1 - video.sigmas[None, :-1],
            "h3_audio_timesteps": 1 - audio.sigmas[None, :-1],
            "h3_step_indices": torch.arange(8)[None],
            "prompt_embeds": torch.ones(1, 1, 4),
            "h3_seq_len": torch.tensor([3]),
            "h3_video_rows": torch.tensor([1]),
            "h3_audio_rows": torch.tensor([1]),
            "h3_position_ids": torch.zeros(1, 3, 3),
            "h3_token_tags": torch.zeros(1, 3),
            "h3_video_indices": torch.tensor([[0]]),
            "h3_audio_indices": torch.tensor([[1]]),
            "h3_text_indices": torch.tensor([[2]]),
            "h3_video_update_mask": torch.ones(1, 1, dtype=torch.bool),
        },
        batch_size=[1],
    )
    data = data.expand(samples).clone()
    tu.assign_non_tensor(
        data,
        micro_batch_size_per_gpu=1,
        pdmd_seed=42,
        pdmd_update_index=1,
        pdmd_fake_score_lr=1e-5,
        pdmd_critic_steps=2,
    )
    return data


class _Engine:
    ulysses_sequence_parallel_size = 1
    model_config = SimpleNamespace(pipeline=SimpleNamespace(num_inference_steps=8))
    optimizer_config = SimpleNamespace(betas=(0.0, 0.9), clip_grad=1.0)

    def __init__(self):
        self.scheduler = [SimpleNamespace(sigmas=torch.tensor(s)) for s in h3_sigma_schedules(8)]
        self.student = torch.nn.Parameter(torch.tensor(0.2))
        self.fake = torch.nn.Parameter(torch.tensor(0.3))
        self.aux_optimizers = {"fake": torch.optim.SGD([self.fake], lr=0.01)}
        self.active = "default"
        self.events = []

    def get_data_parallel_group(self):
        return None

    def get_data_parallel_rank(self):
        return 0

    @contextmanager
    def use_adapter(self, name):
        self.active = name
        try:
            yield
        finally:
            self.active = "default"

    def disable_adapter(self):
        return self.use_adapter("teacher")

    def aux_optimizer_step(self, name, clip_grad):
        assert self.student.grad is None
        norm = torch.nn.utils.clip_grad_norm_([self.fake], clip_grad)
        self.aux_optimizers[name].step()
        self.aux_optimizers[name].zero_grad()
        return norm.item()

    def prepare_model_inputs(self, batch, index):
        return MiniMaxH3PDMD.prepare_model_inputs(
            None,
            self.model_config,
            batch["all_latents"],
            batch["all_timesteps"],
            batch["prompt_embeds"],
            None,
            None,
            None,
            batch,
            index,
        )

    def module(self, hidden_states, audio_hidden_states, timestep_indices, timestep, **kwargs):
        assert timestep_indices.tolist() == [0, 1, 0]
        self.events.append((self.active, torch.is_grad_enabled(), timestep))
        if self.active == "teacher":
            return torch.ones_like(hidden_states), torch.ones_like(audio_hidden_states)
        scale = self.student if self.active == "default" else self.fake
        return tuple(
            scale * torch.linspace(0, 1, x.size(-1)).expand_as(x) for x in (hidden_states, audio_hidden_states)
        )


def test_two_critic_updates_then_student_with_frozen_scores(monkeypatch):
    monkeypatch.setattr(adapter, "get_device_id", lambda: "cpu")
    engine = _Engine()
    config = FSDPDiffusionActorConfig(
        strategy="fsdp2", rollout_n=1, diffusion_loss=DiffusionLossConfig(loss_mode="pdmd")
    )
    result = MiniMaxH3PDMD.forward_backward_batch(engine, _batch(engine.scheduler), partial(diffusion_loss, config))
    assert [(name, grad) for name, grad, _ in engine.events] == [
        ("fake", True),
        ("fake", True),
        ("default", True),
        ("teacher", False),
        ("fake", False),
    ]
    assert not torch.equal(engine.events[0][2], engine.events[1][2])
    torch.testing.assert_close(engine.events[3][2], engine.events[4][2])
    assert engine.active == "default"
    assert engine.fake.grad is None and engine.fake.item() != pytest.approx(0.3)
    assert engine.student.grad.abs() > 0
    assert len(result["metrics"]["pdmd/fake_grad_norm"]) == 2
    assert len(result["loss"]) == 1


def test_multiple_microbatches_report_the_mean_student_loss(monkeypatch):
    monkeypatch.setattr(adapter, "get_device_id", lambda: "cpu")
    engine = _Engine()
    config = FSDPDiffusionActorConfig(
        strategy="fsdp2", rollout_n=1, diffusion_loss=DiffusionLossConfig(loss_mode="pdmd")
    )
    result = MiniMaxH3PDMD.forward_backward_batch(
        engine, _batch(engine.scheduler, samples=2), partial(diffusion_loss, config)
    )
    metrics = result["metrics"]
    assert len(metrics["pdmd/fake_grad_norm"]) == 2
    assert len(metrics["pdmd/fake_score_loss"]) == 4
    assert len(metrics["pdmd/student_loss"]) == 2
    assert sum(result["loss"]) == pytest.approx(sum(metrics["pdmd/student_loss"]) / 2)


@pytest.mark.parametrize(
    "key,match",
    [
        ("h3_step_indices", "contiguous"),
        ("h3_video_update_mask", "T2VA"),
        ("h3_audio_timesteps", "sigma schedules"),
        ("all_timesteps", "sigma schedules"),
    ],
)
def test_replay_rejects_invalid_trajectories(key, match):
    engine = _Engine()
    data = _batch(engine.scheduler)
    data[key].zero_()
    with pytest.raises(ValueError, match=match):
        adapter._prepare(engine, data, torch.Generator().manual_seed(1))
