from types import SimpleNamespace

import torch
from unisupermimic import Critic, Policy, WorldModel

from sharpa_rl_unilab.cli import compose_config
from sharpa_rl_unilab.tasks.sharpa_inhand.terms.action import normalize_control_mode
from sharpa_rl_unilab.training.checkpoints import load_policy, save_supermimic
from sharpa_rl_unilab.training.policy import deterministic_actions, make_models
from sharpa_rl_unilab.training.supermimic_mdp import (
    DELTA_DIM,
    STATE_DIM,
    SharpaStateCodec,
    flatten_state,
    state_difference,
    unflatten_state,
)


def _codec(*, structured=False, target_anchor=None):
    return SharpaStateCodec(
        structured=structured,
        dt=0.05,
        drift_w=0.625,
        lower=torch.full((22,), -0.75),
        upper=torch.full((22,), 0.75),
        action_scale=0.05,
        target_anchor=target_anchor,
    )


def _state(batch=2):
    value = torch.randn(batch, STATE_DIM)
    value[:, 3:7] = torch.nn.functional.normalize(value[:, 3:7], dim=-1)
    value[:, 3] = value[:, 3].abs()
    value[:, 57:67] = value[:, 57:67].clamp(0, 4)
    value[:, -22:] = value[:, -22:].clamp(-0.5, 0.5)
    return unflatten_state(value)


def test_sharpa_codec_and_external_world_model_zero_initialization():
    codec = _codec()
    model = WorldModel(codec, 55, (16,), amp_dtype=None)
    state = _state()
    action = torch.randn(2, 22).clamp(-1, 1)
    context = torch.randn(2, 55)
    following = model.step(state, action, context)

    assert model.inputs(state, action, context).shape == (2, 168)
    assert codec.targets(state, following).shape == (2, DELTA_DIM)
    torch.testing.assert_close(flatten_state(following)[..., :57], flatten_state(state)[..., :57])
    expected_target = (state[-1] + 0.05 * action).clamp(-0.75, 0.75)
    torch.testing.assert_close(following[-1], expected_target)
    torch.testing.assert_close(state_difference(state, following), torch.zeros(2, DELTA_DIM))


def test_structured_codec_targets_round_trip():
    codec = _codec(structured=True)
    state = _state()
    action = torch.randn(2, 22).clamp(-1, 1)
    target = torch.randn(2, DELTA_DIM)
    next_state = codec.integrate(state, target, action)

    recovered = codec.integrate(state, codec.targets(state, next_state), action)
    torch.testing.assert_close(flatten_state(recovered), flatten_state(next_state))


def test_structured_world_model_zero_init_drifts_with_velocity():
    codec = _codec(structured=True)
    model = WorldModel(codec, 55, (16,), amp_dtype=None)
    state = _state()
    following = model.step(state, torch.zeros(2, 22), torch.randn(2, 55))

    position, _, lin_vel, ang_vel, joint_pos, joint_vel, tactile, _ = state
    f_position, _, f_lin_vel, f_ang_vel, f_joint_pos, f_joint_vel, f_tactile, _ = following
    torch.testing.assert_close(f_lin_vel, lin_vel)
    torch.testing.assert_close(f_ang_vel, ang_vel)
    torch.testing.assert_close(f_joint_vel, joint_vel)
    torch.testing.assert_close(f_position, position + 0.05 * lin_vel)
    torch.testing.assert_close(f_joint_pos, joint_pos + 0.05 * joint_vel)
    torch.testing.assert_close(f_tactile, tactile)


def test_default_pose_action_target_is_absolute():
    state = _state()
    action = torch.full((2, 22), 0.5)
    default_pose = torch.full((22,), 0.2)
    codec = _codec(target_anchor=default_pose)

    following = codec.integrate(state, torch.zeros(2, DELTA_DIM), action)
    expected = default_pose + 0.05 * action

    torch.testing.assert_close(following[-1], expected)


def test_control_mode_names_are_semantic_and_legacy_aliases_normalize():
    assert normalize_control_mode("test", "integrated") == "integrated"
    assert normalize_control_mode("test", "direct") == "direct"
    assert normalize_control_mode("test", "incremental") == "integrated"
    assert normalize_control_mode("test", "default_pose") == "direct"


def test_supermimic_default_uses_external_single_stage_policy():
    cfg = compose_config("supermimic", "mujoco", ["training.device=cpu"])
    actor, _, _ = make_models(cfg, "cpu")

    assert cfg.algo.single_stage
    assert cfg.env.actions.hand.control_mode == "direct"
    assert cfg.env.actions.hand.action_scale == 0.25
    assert cfg.protocol.stage == "direct"
    assert isinstance(actor, Policy)
    assert actor.hist == 3
    assert actor.obs_norm.mean.shape == (49,)


def test_supermimic_checkpoint_restores_external_direct_policy(tmp_path):
    cfg = compose_config("supermimic", "mujoco", ["training.device=cpu", "algo.single_stage=true"])
    actor, _, _ = make_models(cfg, "cpu")
    codec = _codec()
    wm = WorldModel(codec, 55, (8,), amp_dtype=None)
    critic = Critic(58, (8,))
    learner = SimpleNamespace(
        wm=wm,
        opt_wm=torch.optim.Adam(wm.parameters()),
        opt_pi=torch.optim.Adam(actor.parameters()),
        opt_v=torch.optim.Adam(critic.parameters()),
    )
    path = tmp_path / "policy.pt"
    save_supermimic(path, cfg, actor, critic, learner, {"received": 0}, 0)

    restored, restored_cfg, snapshot = load_policy(path, configure_runtime=False)
    assert restored_cfg.algo.algo == "supermimic"
    assert snapshot["stage"] == "direct"
    assert snapshot["world_model"]["net.0.weight"].shape == wm.net[0].weight.shape
    assert not any(key.startswith("shared.priv_encoder") for key in snapshot["actor"])
    obs = {"obs": torch.randn(3, 147)}
    torch.testing.assert_close(
        deterministic_actions(restored, obs, "cpu"),
        deterministic_actions(actor, obs, "cpu"),
        rtol=0,
        atol=0,
    )


def test_supermimic_actor_ignores_privileged_observations():
    cfg = compose_config("supermimic", "mujoco", ["training.device=cpu", "algo.single_stage=true"])
    actor, _, _ = make_models(cfg, "cpu")
    obs = {"obs": torch.randn(3, 147), "priv_info": torch.randn(3, 9)}
    first = deterministic_actions(actor, obs, "cpu")
    obs["priv_info"] = torch.randn(3, 9)
    second = deterministic_actions(actor, obs, "cpu")

    torch.testing.assert_close(first, second, rtol=0, atol=0)
