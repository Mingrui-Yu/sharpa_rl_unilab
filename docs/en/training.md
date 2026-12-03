# Training, distillation and evaluation

Install the environment as described in the
[README](../../README.md#installation-and-validation).
Run the following commands from the repository root; see
[in-hand rotation](task.md) for task background.

## 1. Prepare grasp caches

The bundled caches work without configuration. To regenerate all eight scales:

```bash
bash src/sharpa_rl_unilab/tools/sharpa_collect_grasps.sh 0.8 0.9 1 1.1 1.2 1.3 1.4 1.5
```

The script runs an independent PPO grasp task for each scale and writes to
`$XDG_CACHE_HOME/sharpa-rl-unilab/generated/caches/sharpa_grasp_linspace_<scale>.npy`
by default (`XDG_CACHE_HOME` defaults to `~/.cache`). Setting
`SHARPA_RL_UNILAB_ASSET_CACHE` places `generated/` under that custom directory.
Generated data takes precedence over bundled caches and survives asset repair and
manifest updates. Progress and the stop target count individual grasps. To use a custom location,
set the output prefix with the `SHARPA_GRASP_CACHE_PATH` environment variable,
then set `env.events.reset.params.grasp_cache_path` to the same prefix when
training the teacher.

## 2. Train a policy

SuperMimic defaults to HORA teacher training. The external `unisupermimic` package owns
the learner, replay, world-model and imagination updates; this repository provides the
Sharpa state codec, analytic rewards, observations, soft drop termination and record
publishing. PPO, APPO and FlashSAC use the same teacher/student pipeline.

SuperMimic also offers an opt-in single stage. Its actor consumes only the 147-dimensional
measurable observation history; privileged information is used only by the critic and
world-model training, so no distillation is needed:

```bash
uv run sharpa-train --algo supermimic algo.single_stage=true
# MotrixSim is CPU-authoritative with Torch collector buffers and supports the
# same eight fixed-model object scales and grasp caches as MuJoCo/MJWarp:
uv run sharpa-train --algo supermimic --sim motrix algo.single_stage=true
```

MotrixSim uses the eight fixed-model scale variants, but UniSim 2.5.0 does not
yet expose interval body wrenches for those whole-model variants. The Motrix
owner therefore disables the persistent-force event until unisim#517 is
released; reset-time gain, mass, CoM, friction and gravity randomization remain
active.

SuperMimic's actor and world-model optimizers use Muon for eligible hidden
Linear weight matrices and Adam for input/output projections, vectors,
normalizers, and all critic parameters. Muon uses `match_rms_adamw` scaling so
the existing learning rate is reused. Set `algo.pi_opt=adam` and/or
`algo.wm_opt=adam` to restore Adam for either network.

```bash
uv run sharpa-train --algo supermimic
uv run sharpa-train --algo appo
uv run sharpa-train --algo ppo
uv run sharpa-train --algo flashsac
# All algorithms support MJWarp on CUDA; its dependencies are installed by default:
uv run sharpa-train --algo supermimic --sim mjwarp
uv run sharpa-train --algo appo --sim mjwarp
uv run sharpa-train --algo ppo --sim mjwarp
uv run sharpa-train --algo flashsac --sim mjwarp
```

The default output directory is `logs/<algorithm>/seed_<seed>_<timestamp>/`.
Default training saves `teacher_final.pt`; optional single-stage SuperMimic saves
`policy_final.pt`. Both include the run configuration and normalization statistics.
Configuration snapshots, `metrics.jsonl` and TensorBoard logs are saved in the same directory.

## 3. Distill an HORA student

For default SuperMimic, PPO, APPO or FlashSAC, load a teacher and train a history
encoder to match its privileged representation. The teacher's policy and base
normalization statistics remain frozen. Optional single-stage SuperMimic neither
needs nor supports this step.

```bash
uv run sharpa-distill --checkpoint /path/to/teacher_final.pt
```

Replace `/path/to/teacher_final.pt` with the actual HORA teacher path.
The default output directory is
`logs/hora_distill/<algorithm>_seed_<seed>_<timestamp>/`, with the final model
saved as `student_final.pt`.

## 4. Evaluate and compare algorithms

Specify the checkpoint directly for evaluation:

```bash
uv run sharpa-eval --checkpoint /path/to/policy_final.pt
uv run sharpa-eval --checkpoint /path/to/teacher_final.pt
```

Replace the path with the actual file; use `student_final.pt` to evaluate a student.

By default, evaluation uses 3 evaluation seeds for each of the eight scales,
with 10 episodes per seed. Each episode lasts at most 20 seconds; episodes that
end early in a drop are not rerun. Results give equal weight to each scale.
Recorded metrics include return, survival time, drop rate, signed rotation angle
and rotation speed calculated over both the fixed window and actual survival
time. Results are saved beside the checkpoint as `<model_name>.evaluation.json`,
with the scene manifest in `scenes.json`.

Evaluation runs the manifest concurrently in cross-scale batched TorchEnvs; use
`evaluation.batch_size=N` to change the maximum batch size (default 256), or 1
for serial scheduling. Fixed model variants are assigned explicitly per slot.
Reset seeds, perturbation streams, terminal state and metrics are slot-local.
Finished slots become ignored spectators instead of repeatedly replaying their
resets while longer episodes continue. All manager randomness uses UniLab's
Torch `ManagerRng` owner, including persistent forces on MuJoCo/MJWarp and
observation noise; no NumPy simulation RNG is installed. Replaying the same
manifest and batch configuration is deterministic. Different batch sizes can
amplify small backend floating-point differences in contact-rich MJWarp
trajectories, so cross-batch bit equality is not guaranteed.

To train all four algorithms:

```bash
uv run sharpa-compare
```

By default, this trains one teacher seed per algorithm. Append `--distill` for
distillation or `--eval` for evaluation. `--num-seeds N` selects N consecutive
seeds starting from each algorithm's configured seed. Default distillation covers
all four algorithms; evaluation starts after all training finishes.

Outputs go to `logs/compare/seed_<seed>_<timestamp>/<algorithm>/`, with HORA students
in its `student/` subdirectory. All evaluations share the scene manifest in the
first seed directory. Each algorithm uses its own budget; equal sample counts
or elapsed time are not guaranteed. The command does not aggregate multiple
seeds or create plots. For comparisons across seeds, treat training seeds as
independent replicates, rather than treating episodes as independent training runs.

Optional evaluation diagnostics are enabled with `evaluation.diagnostics=true`.
They report visited-state std, action saturation (`abs(action)>0.99`), adjacent
action RMS differences, joint-position second-difference RMS, and target-limit
frequency. Each episode is measured separately, including its terminal step;
scale-weighted summaries average episode metrics without joining reset boundaries.
The diagnostics use no policy random samples and leave evaluation trajectories
unchanged.

## 5. Common settings and compatibility

Append Hydra overrides to training commands. Use
`uv run sharpa-train --algo appo --cfg` to inspect the full merged configuration.
See the [common configuration](../../src/sharpa_rl_unilab/conf/common/sharpa_inhand.yaml)
for shared parameters and the [configuration directory](../../src/sharpa_rl_unilab/conf)
for algorithm parameters.

For example, reduce the number of teacher environments:

```bash
uv run sharpa-train --algo appo training.num_envs=1024
```

| Setting | Parameter and default |
| --- | --- |
| Teacher environments | `training.num_envs=2048` |
| Output directory | Created automatically by default; use `training.log_dir=/path/to/new_run` to specify a directory that does not yet exist |
| Device | `training.device=cuda:0`; `null` selects CUDA, MPS or CPU automatically; APPO's `algo.collector_device=null` follows the learner |
| Threads per process | `training.torch_threads.*`: 4 intra-op and 1 inter-op thread each for learner and collector |
| Training iterations | `algo.max_iterations`: 3000 for SuperMimic, 2000 for FlashSAC, 501 for PPO/APPO |
| Save interval | `algo.save_interval`: 50 for PPO/APPO, 1000 for SuperMimic, 500 for FlashSAC; 0 disables intermediate saves, but the final checkpoint is still saved on normal completion |
| SuperMimic updates and compilation | `algo.utd=1.6` controls updates per real collection step; CUDA defaults to `algo.compile=true` for multi-step world-model and imagination graphs |
| SuperMimic optimizers | `algo.pi_opt=muon` and `algo.wm_opt=muon`; either accepts `adam` to restore the previous optimizer |
| FlashSAC precision | `algo.use_amp=true`; set to `false` to disable mixed precision |
| Student budget | `distillation.transitions=100000000`, `distillation.num_envs=4096` |
| Student learning rate | `distillation.learning_rate=0.0003` |
| Student saves and logs | `distillation.save_every=10000000`, `distillation.log_every=10000`, in transitions |
| Logging | Teacher logs every iteration; `training.logger=none` disables TensorBoard, while `no_print` keeps only JSONL |
| Video | Saves `play_video.mp4` after training by default; `training.no_play=true` disables recording |

Use `uv run tensorboard --logdir logs` to view curves, with the number of newly
received transitions on the horizontal axis. Intermediate SuperMimic checkpoints
are named `policy_iteration_N.pt`; HORA teacher checkpoints use `teacher_iteration_N.pt`.
Sample counts and data reuse are recorded separately; iteration counts cannot
determine the actual number of samples.

Video is for inspecting behavior; quantitative evaluation must be run separately.
Headless Linux machines require EGL or OSMesa; see the
[README](../../README.md#train-evaluate-and-distill) for installation instructions.

See the [architecture](architecture.md) for implementation contracts.

The current layout requires tactile inputs, friction privilege, no gravity privilege,
three actor/critic history frames and 30 proprioceptive history frames. Incompatible
combinations fail during construction; this interface does not support variable dimensions.
