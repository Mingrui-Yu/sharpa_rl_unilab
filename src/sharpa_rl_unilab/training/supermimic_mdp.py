"""Sharpa task adapter for the external Uni-SuperMimic learner."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from unilab.base.torch_env import TorchEnvState
from unisupermimic.contracts import STATE_KEY, TRANSITION_KEY, MdpBase, TensorSpec
from unisupermimic.contracts.geometry import mat_to_quat, matmul, quat_to_mat, so3_exp, so3_log

from sharpa_rl_unilab.tasks.sharpa_inhand.protocol import (
    ACTION_DIM,
    ACTOR_HISTORY,
    FRAME_DIM,
    PRIV_DIM,
)
from sharpa_rl_unilab.tasks.sharpa_inhand.terms.constants import SOURCE_DEFAULT_HAND_JOINT_POS

CONTEXT_DIM = 55
CONTEXT_SPLITS = (22, 22, 1, 1, 3, 1, 3, 1, 1)
TACTILE_DIM = 2 * (FRAME_DIM - 2 * ACTION_DIM)
PHYSICAL_DIM = 13 + 2 * ACTION_DIM
STATE_DIM = PHYSICAL_DIM + TACTILE_DIM + ACTION_DIM
DELTA_DIM = 12 + 2 * ACTION_DIM + TACTILE_DIM
DRIFT_W = 0.625
State = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


def unflatten_state(value: torch.Tensor) -> State:
    tactile_end = PHYSICAL_DIM + TACTILE_DIM
    return (
        value[..., 0:3],
        quat_to_mat(value[..., 3:7]),
        value[..., 7:10],
        value[..., 10:13],
        value[..., 13 : 13 + ACTION_DIM],
        value[..., 13 + ACTION_DIM : PHYSICAL_DIM],
        value[..., PHYSICAL_DIM:tactile_end],
        value[..., tactile_end:],
    )


def flatten_state(state: State) -> torch.Tensor:
    position, rotation, lin_vel, ang_vel, joint_pos, joint_vel, tactile, target = state
    return torch.cat(
        (position, mat_to_quat(rotation), lin_vel, ang_vel, joint_pos, joint_vel, tactile, target),
        -1,
    )


def state_features(state: State) -> torch.Tensor:
    position, rotation, lin_vel, ang_vel, joint_pos, joint_vel, tactile, target = state
    return torch.cat(
        (
            position,
            rotation[..., :, :2].flatten(-2),
            lin_vel,
            ang_vel,
            joint_pos,
            joint_vel,
            tactile,
            target,
        ),
        -1,
    )


def state_difference(state: State, next_state: State) -> torch.Tensor:
    position, rotation, lin_vel, ang_vel, joint_pos, joint_vel, tactile, _ = state
    next_position, next_rotation, next_lin_vel, next_ang_vel, next_joint_pos, next_joint_vel, next_tactile, _ = (
        next_state
    )
    return torch.cat(
        (
            next_position - position,
            so3_log(matmul(rotation.transpose(-1, -2), next_rotation)),
            next_lin_vel - lin_vel,
            next_ang_vel - ang_vel,
            next_joint_pos - joint_pos,
            next_joint_vel - joint_vel,
            next_tactile - tactile,
        ),
        -1,
    )


def semi_implicit_drift(
    state: State,
    next_lin_vel: torch.Tensor,
    next_ang_vel: torch.Tensor,
    next_joint_vel: torch.Tensor,
    dt: float,
    drift_w: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _, _, lin_vel, ang_vel, _, joint_vel, _, _ = state
    old_weight = dt * (1.0 - drift_w)
    new_weight = dt * drift_w
    return (
        old_weight * lin_vel + new_weight * next_lin_vel,
        old_weight * ang_vel + new_weight * next_ang_vel,
        old_weight * joint_vel + new_weight * next_joint_vel,
    )


class SharpaStateCodec:
    """Codec for the Sharpa object/hand/tactile/position-target state."""

    def __init__(
        self,
        *,
        structured: bool,
        dt: float,
        drift_w: float,
        lower: torch.Tensor,
        upper: torch.Tensor,
        action_scale: float,
        target_anchor: torch.Tensor | None,
    ):
        self.structured = structured
        self.dt = float(dt)
        self.drift_w = float(drift_w)
        self.lower = lower
        self.upper = upper
        self.action_scale = float(action_scale)
        self.target_anchor = target_anchor
        self.state_dim = STATE_DIM
        self.feature_dim = STATE_DIM + 2
        self.increment_dim = DELTA_DIM
        self.action_dim = ACTION_DIM
        floor = [5e-3] * 3 + [5e-3] * 3 + [2e-2] * 3 + [5e-2] * 3
        floor += [3e-3] * ACTION_DIM + [5e-2] * ACTION_DIM + [5e-3] * TACTILE_DIM
        self.error_floor = torch.tensor(floor, dtype=torch.float32, device=lower.device)

    def flatten(self, state: State) -> torch.Tensor:
        return flatten_state(state)

    def unflatten(self, value: torch.Tensor) -> State:
        return unflatten_state(value)

    def features(self, state: State) -> torch.Tensor:
        return state_features(state)

    def increments(self, state: State, next_state: State) -> torch.Tensor:
        return state_difference(state, next_state)

    def targets(self, state: State, next_state: State) -> torch.Tensor:
        increments = self.increments(state, next_state)
        if not self.structured:
            return increments
        d_position, d_rotation, d_lin_vel, d_ang_vel, d_joint_pos, d_joint_vel, d_tactile = (
            increments.split((3, 3, 3, 3, ACTION_DIM, ACTION_DIM, TACTILE_DIM), -1)
        )
        position_drift, rotation_drift, joint_drift = semi_implicit_drift(
            state, next_state[2], next_state[3], next_state[5], self.dt, self.drift_w
        )
        return torch.cat(
            (
                d_position - position_drift,
                d_rotation - rotation_drift,
                d_lin_vel,
                d_ang_vel,
                d_joint_pos - joint_drift,
                d_joint_vel,
                d_tactile,
            ),
            -1,
        )

    def integrate(self, state: State, target: torch.Tensor, action: torch.Tensor) -> State:
        position, rotation, lin_vel, ang_vel, joint_pos, joint_vel, tactile, target_position = state
        d_position, d_rotation, d_lin_vel, d_ang_vel, d_joint_pos, d_joint_vel, d_tactile = (
            target.split((3, 3, 3, 3, ACTION_DIM, ACTION_DIM, TACTILE_DIM), -1)
        )
        next_lin_vel = lin_vel + d_lin_vel
        next_ang_vel = ang_vel + d_ang_vel
        next_joint_vel = joint_vel + d_joint_vel
        if self.structured:
            position_drift, rotation_drift, joint_drift = semi_implicit_drift(
                state, next_lin_vel, next_ang_vel, next_joint_vel, self.dt, self.drift_w
            )
            d_position = d_position + position_drift
            d_rotation = d_rotation + rotation_drift
            d_joint_pos = d_joint_pos + joint_drift
        anchor = target_position if self.target_anchor is None else self.target_anchor
        next_target = (anchor + self.action_scale * action.clamp(-1, 1)).clamp(
            self.lower, self.upper
        )
        return (
            position + d_position,
            matmul(rotation, so3_exp(d_rotation)),
            next_lin_vel,
            next_ang_vel,
            joint_pos + d_joint_pos,
            next_joint_vel,
            (tactile + d_tactile).clamp(0, 4),
            next_target,
        )

    def error(self, predicted: State, target: State) -> torch.Tensor:
        return self.increments(target, predicted)

    def to(self, device: str | torch.device) -> "SharpaStateCodec":
        device = torch.device(device)
        if device == self.error_floor.device:
            return self
        new = copy.copy(self)
        for name in ("lower", "upper", "error_floor"):
            setattr(new, name, getattr(self, name).to(device))
        if self.target_anchor is not None:
            new.target_anchor = self.target_anchor.to(device)
        return new

    def spec(self) -> dict[str, Any]:
        return {
            "type": "sharpa_hand_object",
            "structured": self.structured,
            "dt": self.dt,
            "drift_w": self.drift_w,
        }


class SharpaSuperMimicCapture:
    def __init__(self, env):
        self.env = env
        self.observation = env.observation_manager.get_term_cfg("actor", "frame").func
        self.action = env.action_manager.get_term("hand")
        self.reset = env.event_manager.get_term_cfg("reset").func
        self.randomization = env.event_manager.get_term_cfg("domain_randomization").func
        self._context = torch.empty(
            (env.num_envs, CONTEXT_DIM), dtype=torch.float32, device=env.device
        )
        self.refresh()

    def refresh(self, env_ids=None):
        ids = (
            torch.arange(self.env.num_envs, dtype=torch.int64, device=self.env.device)
            if env_ids is None
            else env_ids.to(device=self.env.device, dtype=torch.int64)
        )
        if ids.numel() == 0:
            return
        dr = self.randomization
        task = self.reset
        context = torch.cat(
            (
                dr.kp,
                dr.kd,
                dr.friction_scale,
                dr.mass[:, None],
                dr.com_offset,
                dr.scale,
                task.object_pos_anchor,
                task.reset_height_lower[:, None],
                task.reset_height_upper[:, None],
            ),
            dim=-1,
        )
        self._context[ids] = context[ids]

    def __call__(self) -> dict[str, torch.Tensor]:
        source = self.observation.snapshot(self.env.env)
        state = torch.cat(
            (
                source.object_pos,
                source.object_quat,
                source.object_linvel,
                source.object_angvel,
                source.dof_pos,
                source.dof_vel,
                source._clean_tactile,
                source._tactile_output,
                self.action.target,
            ),
            dim=-1,
        )
        return {"s": state, "xi": self._context}


class SharpaSuperMimicMDP(MdpBase):
    """Sharpa reward, observations and termination for Uni-SuperMimic."""

    uses_previous_action = False
    goal_dim = 0
    context_dim = CONTEXT_DIM
    history_length = ACTOR_HISTORY
    max_step_reward = 1.0
    aux_advance_reads_step = False

    def __init__(self, env, cfg, device, *, include_privileged_observation: bool):
        self.device = torch.device(device)
        action = env.action_manager.get_term("hand")

        def tensor(value):
            if isinstance(value, torch.Tensor):
                return value.to(device=self.device, dtype=torch.float32)
            return torch.as_tensor(np.asarray(value), dtype=torch.float32, device=self.device)

        self.default = tensor(SOURCE_DEFAULT_HAND_JOINT_POS)
        self.mid = tensor((action.ctrl_lower + action.ctrl_upper) / 2)
        self.range = tensor(action.ctrl_upper - action.ctrl_lower)
        lower = tensor(action._target_lower)
        upper = tensor(action._target_upper)
        self.rotation_axis = tensor(env.event_manager.get_term_cfg("reset").func._rotation_axis)
        self.dt = float(env.step_dt)
        self.include_privileged_observation = include_privileged_observation
        self.obs_dim = FRAME_DIM + PRIV_DIM if include_privileged_observation else FRAME_DIM
        reward_cfg = getattr(env.cfg, "rewards", None)
        if reward_cfg is None:
            reward_cfg = env.cfg.reward
        self.reward_weights = {
            name: float(reward_cfg[name].weight)
            for name in ("rotate", "obj_linvel", "pose_diff", "torque", "work", "object_pos")
        }
        self.codec = SharpaStateCodec(
            structured=bool(cfg.algo.get("wm_structured", True)),
            dt=self.dt,
            drift_w=float(cfg.algo.get("wm_drift_w", DRIFT_W)),
            lower=lower,
            upper=upper,
            action_scale=float(action._action_scale),
            target_anchor=self.default if getattr(action, "control_mode", "integrated") == "direct" else None,
        )

    @property
    def aux_schema(self) -> Mapping[str, TensorSpec]:
        return {"task": TensorSpec((CONTEXT_DIM,), torch.float32)}

    def advance_aux(self, aux: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return dict(aux)

    @staticmethod
    def context_parts(context: torch.Tensor):
        return context.split(CONTEXT_SPLITS, -1)

    def priv(self, state: State, context: torch.Tensor) -> torch.Tensor:
        position = state[0]
        _, _, friction, mass, com, scale, anchor, _, _ = self.context_parts(context)
        return torch.cat((position - anchor, friction, mass, com, scale), -1)

    def frame(self, state: State, *, noisy: bool) -> torch.Tensor:
        joint_pos, tactile = state[4], state[6]
        normalized = 2 * (joint_pos - self.mid) / (self.range + 1e-8)
        if noisy:
            normalized = normalized + (2 * torch.rand_like(normalized) - 1) * 0.02
        contact = tactile[..., 5:] if noisy else tactile[..., :5]
        return torch.cat((normalized, state[7], contact), -1).clamp(-5, 5)

    def observe(
        self,
        state: State,
        previous_action: torch.Tensor | None,
        context: torch.Tensor,
        aux: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        del previous_action, context
        frame = self.frame(state, noisy=True)
        if not self.include_privileged_observation:
            return frame
        return torch.cat((frame, self.priv(state, aux["task"])), -1)

    def add_noise(self, obs: torch.Tensor) -> torch.Tensor:
        return obs

    def reward(
        self,
        state: State,
        aux: dict[str, torch.Tensor],
        action: torch.Tensor,
        previous_action: torch.Tensor | None,
    ) -> torch.Tensor:
        del action, previous_action
        context = aux["task"]
        position, _, lin_vel, ang_vel, joint_pos, joint_vel, _, target = state
        kp, kd, _, _, _, _, anchor, _, _ = self.context_parts(context)
        torques = kp * (target - joint_pos) - kd * joint_vel
        weights = self.reward_weights
        reward = (
            weights["rotate"] * (ang_vel * self.rotation_axis).sum(-1).clamp(-0.5, 0.5)
            + weights["obj_linvel"] * lin_vel.abs().sum(-1)
            + weights["pose_diff"] * (joint_pos - self.default).square().sum(-1)
            + weights["torque"] * torques.square().sum(-1)
            + weights["work"] * (torques * joint_vel).sum(-1).square()
            + weights["object_pos"] / ((position - anchor).norm(dim=-1) + 0.001)
        )
        return reward * self.dt

    def soft_termination(self, state: State, aux: dict[str, torch.Tensor]) -> torch.Tensor:
        height = state[0][..., 2]
        *_, lower, upper = self.context_parts(aux["task"])
        lower, upper = lower.squeeze(-1), upper.squeeze(-1)
        alive = (1 - torch.sigmoid((height - upper) / 0.002)) * (
            1 - torch.sigmoid((lower - height) / 0.002)
        )
        return 1 - alive

    def critic_features(
        self, state: State, aux: dict[str, torch.Tensor], normalized_context: torch.Tensor
    ) -> torch.Tensor:
        del aux
        return torch.cat((self.frame(state, noisy=False), self.priv(state, normalized_context)), -1)

    def normalize_context(self, context: torch.Tensor) -> torch.Tensor:
        return context

    def valid_imagination_start(
        self, state: State, aux: dict[str, torch.Tensor], horizon: int
    ) -> torch.Tensor:
        del aux, horizon
        return torch.ones(state[0].shape[:-1], dtype=torch.bool, device=state[0].device)

    def to(self, device: str | torch.device) -> "SharpaSuperMimicMDP":
        device = torch.device(device)
        if device == self.device:
            return self
        new = copy.copy(self)
        new.device = device
        new.codec = self.codec.to(device)
        for name in ("default", "mid", "range", "rotation_axis"):
            setattr(new, name, getattr(self, name).to(device))
        return new


class SharpaSuperMimicEnv:
    """Publish Uni-SuperMimic records around the Sharpa manager environment."""

    def __init__(self, env, capture: SharpaSuperMimicCapture, mdp: SharpaSuperMimicMDP, seed: int):
        self.env = env
        self.capture = capture
        self.mdp = mdp
        self.seed = int(seed)
        self._ep_step = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        self.last_reward_parity = torch.zeros((), dtype=torch.float32, device=env.device)

    @property
    def num_envs(self) -> int:
        return self.env.num_envs

    @property
    def device(self):
        return self.env.device

    @property
    def state(self) -> TorchEnvState | None:
        return self.env.state

    @property
    def supermimic_mdp(self) -> SharpaSuperMimicMDP:
        return self.mdp

    def _record(self, values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            "s": values["s"],
            "xi": values["xi"],
            "task": values["xi"],
            "ep_step": self._ep_step.clone(),
        }

    def init_state(self) -> TorchEnvState:
        self.env.reset(seed=self.seed)
        self.capture.refresh()
        self._ep_step.zero_()
        assert self.env.state is not None
        self.env.state.info[STATE_KEY] = self._record(self.capture())
        return self.env.state

    def step(self, actions: torch.Tensor) -> TorchEnvState:
        current = self.capture()
        current_ep_step = self._ep_step.clone()
        state = self.env.step(actions)
        following = self.capture()
        reward = state.reward.detach().to(dtype=torch.float32)
        terminated = state.terminated.detach()
        truncated = state.truncated.detach() & ~terminated
        done = terminated | truncated
        analytic_reward = self.mdp.reward(
            self.mdp.codec.unflatten(following["s"]),
            {"task": current["xi"]},
            actions,
            None,
        )
        self.last_reward_parity = (analytic_reward - reward).abs().mean().detach()
        transition = {
            "s": current["s"],
            "s1": following["s"],
            "a": actions.detach().to(dtype=torch.float32),
            "xi": current["xi"],
            "task": current["xi"],
            "r": reward,
            "ep_step": current_ep_step,
            "done": done,
            "term": terminated,
        }
        ids = done.nonzero(as_tuple=False).flatten()
        if ids.numel():
            self.env.reset(ids)
            self.capture.refresh(ids)
        self._ep_step.copy_(torch.where(done, torch.zeros_like(self._ep_step), self._ep_step + 1))
        info = dict(state.info)
        info[TRANSITION_KEY] = transition
        info[STATE_KEY] = self._record(self.capture())
        self.env.state = TorchEnvState(
            state.obs, reward, terminated, truncated, info, state.final_observation
        )
        return self.env.state

    def close(self) -> None:
        self.env.close()


__all__ = [
    "ACTOR_HISTORY",
    "CONTEXT_DIM",
    "DELTA_DIM",
    "DRIFT_W",
    "PRIV_DIM",
    "STATE_DIM",
    "SharpaStateCodec",
    "SharpaSuperMimicCapture",
    "SharpaSuperMimicEnv",
    "SharpaSuperMimicMDP",
    "State",
    "flatten_state",
    "state_difference",
    "unflatten_state",
]