"""Sharpa SuperMimic training through the external Uni-SuperMimic learner."""

from __future__ import annotations

import time
from contextlib import ExitStack
from pathlib import Path
from typing import Literal, cast

import torch
from tensordict import TensorDict
from unisupermimic import RunConfig, SuperMimicConfig, SuperMimicEnv, SuperMimicLearner

from sharpa_rl_unilab.tasks.sharpa_inhand.protocol import ACTOR_DIM, FRAME_DIM
from sharpa_rl_unilab.tasks.sharpa_inhand.teacher_env import SharpaTeacherEnv

from .checkpoints import save_supermimic, save_teacher
from .logging import TrainingLogger, create_run, training_counters
from .policy import make_actor
from .supermimic_mdp import SharpaSuperMimicCapture, SharpaSuperMimicEnv, SharpaSuperMimicMDP


class _TeacherPolicy(torch.nn.Module):
    """Expose the existing privileged HORA actor through Uni-SuperMimic's actor protocol."""

    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        self._history: torch.Tensor | None = None

    @property
    def muon_modules(self):
        return (self.actor.shared.priv_encoder, self.actor.shared.trunk)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor | None) -> torch.Tensor:
        del goal
        actor_obs = obs_hist[..., :FRAME_DIM].flatten(-2)
        priv_info = obs_hist[..., -1, FRAME_DIM:]
        return self.actor.policy(
            TensorDict(
                {"actor": actor_obs, "priv_info": priv_info},
                batch_size=obs_hist.shape[0],
            )
        ).deterministic()

    @torch.no_grad()
    def update_normalizers(self, obs: torch.Tensor, goal: torch.Tensor | None) -> None:
        del goal
        if self._history is None:
            self._history = obs.unsqueeze(1).repeat(1, 3, 1)
        else:
            self._history = torch.cat((self._history[:, 1:], obs.unsqueeze(1)), dim=1)
        self.actor.shared.obs_normalizer.update(
            self._history[..., :FRAME_DIM].reshape(-1, ACTOR_DIM)
        )


def _supermimic_config(cfg) -> SuperMimicConfig:
    algo = cfg.algo
    return SuperMimicConfig(
        buffer_steps=int(algo.buffer_steps),
        utd=float(algo.utd),
        horizon=int(algo.horizon),
        wm_hidden=tuple(int(value) for value in algo.wm_hidden),
        policy_hidden=tuple(int(value) for value in cfg.model.actor_hidden_dims),
        critic_hidden=tuple(int(value) for value in cfg.model.critic_hidden_dims),
        wm_window=int(algo.wm_window),
        wm_batches=int(algo.wm_batches),
        wm_batch=int(algo.wm_batch),
        pi_batch=int(algo.pi_batch),
        lr=float(algo.learning_rate),
        lr_schedule="constant",
        pi_opt=cast(Literal["adam", "muon"], str(algo.pi_opt)),
        wm_opt=cast(Literal["adam", "muon"], str(algo.wm_opt)),
        pi_ema=float(algo.pi_ema),
        gamma=float(algo.gamma),
        lam=float(algo.lam),
        critic_epochs=int(algo.critic_epochs),
        critic_minibatches=int(algo.critic_minibatches),
        normalize_values=False,
        warmup_steps=int(algo.warmup_steps),
        wm_only_iterations=int(algo.wm_only_iters),
        action_noise_std=float(algo.action_noise),
        action_clip=1.0,
        amp="bf16" if bool(algo.use_amp) else "none",
        compile=bool(algo.compile),
        collect_graph=None if bool(algo.get("single_stage", False)) else False,
    )


class _SharpaSink:
    def __init__(self, run: Path, cfg, env: SharpaSuperMimicEnv, started: float):
        self.cfg = cfg
        self.env = env
        self.started = started
        self.logger = TrainingLogger(run, cfg, int(cfg.algo.max_iterations))
        self.run = run
        self.counters = training_counters()
        self.learner: SuperMimicLearner | None = None
        self._finished = False

    def start(self, run, *, num_envs: int, start_iteration: int, wm_only_iterations: int) -> None:
        del num_envs, start_iteration, wm_only_iterations
        self.logger.start(status="Warming up Sharpa world model replay...")

    def on_status(self, status: str) -> None:
        self.logger.status(status)

    def on_warmup_done(self) -> None:
        pass

    def on_iteration(self, report) -> None:
        cfg = self.cfg.algo
        policy_updates = int(report.policy_updated)
        critic_updates = policy_updates * int(cfg.critic_epochs) * int(cfg.critic_minibatches)
        self.counters["collected"] = report.sim_steps
        self.counters["received"] = report.sim_steps
        self.counters["training_samples"] += (
            int(cfg.wm_batches) * int(cfg.wm_batch) * int(cfg.wm_window)
            + policy_updates * int(cfg.pi_batch) * int(cfg.horizon) * (1 + critic_updates)
        )
        self.counters["optimizer_updates"] += int(cfg.wm_batches) + policy_updates + critic_updates
        self.counters["actor_updates"] += policy_updates
        self.counters["critic_updates"] += critic_updates
        self.counters["policy_version"] = report.iteration
        metrics = {
            "loss/world_model": report.metrics["wm_loss"],
            "loss/world_model_last": report.metrics["wm_err8"],
            "loss/actor": report.metrics["pi_loss"],
            "loss/critic": report.metrics["v_loss"],
            "loss/actor_grad_norm": report.metrics["pi_gradnorm"],
            "imagination/reward": report.metrics["imag_rew"],
            "imagination/survival": report.metrics["imag_survival"],
            "sim/reward": report.collect.get("sim_rew") or 0.0,
            "sim/reward_parity": float(self.env.last_reward_parity),
            "episode/length": report.collect.get("ep_len") or 0.0,
            "episode/timeout_rate": report.collect.get("term_frac") or 0.0,
            **self.counters,
            "wall_seconds": time.monotonic() - self.started,
        }
        self.logger.log(
            metrics,
            timings={"iteration_time": report.iteration_time, "train_time": report.learn_time},
        )

    def on_checkpoint(self, path: Path) -> None:
        del path
        assert self.learner is not None
        prefix = "policy" if bool(self.cfg.algo.get("single_stage", False)) else "teacher"
        checkpoint = _save(
            self.run / f"{prefix}_iteration_{self.counters['policy_version']}.pt",
            self.cfg,
            self.learner,
            self.counters,
            self.started,
        )
        self.logger.log_save(str(checkpoint))

    def finish(self) -> None:
        self._finished = True
        self.logger.finish()

    def close(self) -> None:
        if not self._finished:
            self.logger.close()


def _deployed_actor(learner):
    module = learner.pi_avg.module if learner.pi_avg is not None else learner.actor_module
    return getattr(module, "actor", module)


def _save(path, cfg, learner, counters, started):
    save = save_supermimic if bool(cfg.algo.get("single_stage", False)) else save_teacher
    actor = _deployed_actor(learner)
    return save(
        path,
        cfg,
        actor,
        learner.critic,
        learner,
        counters,
        time.monotonic() - started,
    )


def train_supermimic(cfg, started):
    single_stage = bool(cfg.algo.get("single_stage", False))
    cfg.protocol.stage = "direct" if single_stage else "teacher"
    run = create_run(cfg)
    with ExitStack() as resources:
        env = SharpaTeacherEnv(cfg, int(cfg.algo.num_envs), auto_reset=False)
        resources.callback(env.close)
        capture = SharpaSuperMimicCapture(env)
        mdp = SharpaSuperMimicMDP(
            env,
            cfg,
            cfg.training.device,
            include_privileged_observation=not single_stage,
        )
        supermimic_env = SharpaSuperMimicEnv(env, capture, mdp, int(cfg.algo.seed))
        actor = None
        if not single_stage:
            torch.manual_seed(int(cfg.algo.seed))
            actor = _TeacherPolicy(make_actor(cfg, cfg.training.device))
        learner = SuperMimicLearner(
            cast(SuperMimicEnv, supermimic_env),
            _supermimic_config(cfg),
            run,
            device=cfg.training.device,
            actor=actor,
            seed=int(cfg.algo.seed),
        )
        sink = _SharpaSink(run, cfg, supermimic_env, started)
        sink.learner = learner
        checkpoint_every = int(cfg.algo.save_interval) or int(cfg.algo.max_iterations)
        try:
            learner.train(
                run=RunConfig(
                    iterations=int(cfg.algo.max_iterations),
                    log_every=1,
                    checkpoint_every=checkpoint_every,
                ),
                sink=sink,
            )
            final = run / ("policy_final.pt" if single_stage else "teacher_final.pt")
            _save(final, cfg, learner, sink.counters, started)
            sink.logger.log_save(str(final))
            return final
        finally:
            learner.close()
