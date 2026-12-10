# pylint: disable=protected-access

"""
Trains FB / soft FB agents on a static, offline dataset and
evaluates their performance periodically.
"""

import yaml
import torch
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path

from zero_shot_rl.agents.workspaces import OfflineRLWorkspace
from zero_shot_rl.agents.fb.agent import FB
from zero_shot_rl.agents.soft_fb.agent import SoftFB
from zero_shot_rl.agents.fb.replay_buffer import FBReplayBuffer
from zero_shot_rl.envs.rewards import RewardFunctionConstructor
from zero_shot_rl.runs import RunDir
from zero_shot_rl.utils import set_seed_everywhere, BASE_DIR

parser = ArgumentParser()
parser.add_argument("algorithm", type=str, choices=["fb", "soft_fb"])
parser.add_argument("domain_name", type=str)
parser.add_argument("exploration_algorithm", type=str)
parser.add_argument("--wandb_logging", type=str, default="False")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--eval_seed", type=int, default=0,
                    help="evaluation episode i runs in an environment seeded with eval_seed + i")
parser.add_argument("--discount", type=float, default=0.98)
parser.add_argument("--z_dimension", type=int, default=50)
parser.add_argument("--train_task", type=str)
parser.add_argument("--dataset_transitions", type=int, default=100000)
parser.add_argument("--eval_tasks", nargs="+", required=True)
parser.add_argument("--learning_steps", type=int, default=1000000)
parser.add_argument("--z_inference_steps", type=int, default=10000)
parser.add_argument("--run_name", type=str, default=None,
                    help="run directory name (default: <domain>-<dataset>-seed<seed>-<UTC time>)")
parser.add_argument("--runs_dir", type=str, default=str(BASE_DIR / "artifacts" / "runs"),
                    help="runs go to <runs_dir>/<algorithm>/<run_name>")
parser.add_argument("--action_condition_index", type=int)
parser.add_argument("--action_condition_value", type=float)
parser.add_argument("--dataset_path", type=str, default=None)
args = parser.parse_args()

if args.wandb_logging == "True":
    args.wandb_logging = True
elif args.wandb_logging == "False":
    args.wandb_logging = False
else:
    raise ValueError("wandb_logging must be either True or False")

# action condition for subsampling dataset
if args.action_condition_index is not None:
    args.action_condition = {args.action_condition_index: args.action_condition_value}
else:
    args.action_condition = None

config_path = BASE_DIR / "zero_shot_rl" / "agents" / args.algorithm / "config.yaml"

with open(config_path, "rb") as f:
    config = yaml.safe_load(f)

config.update(vars(args))
config["device"] = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else ("mps" if torch.backends.mps.is_built() else "cpu")
)

set_seed_everywhere(config["seed"])

# setup dataset
if config["dataset_path"] is not None:
    dataset_path = Path(config["dataset_path"])
else:
    dataset_path = (
        BASE_DIR
        / "datasets"
        / config["domain_name"]
        / config["exploration_algorithm"]
        / "dataset.npz"
    )
relabel = False

# setup multi-reward environment
reward_constructor = RewardFunctionConstructor(
    domain_name=config["domain_name"],
    task_names=config["eval_tasks"],
    seed=config["seed"],
    device=config["device"],
)

observation_length = reward_constructor._env.observation_spec()["observations"].shape[0]
action_length = reward_constructor._env.action_spec().shape[0]

if config["algorithm"] == "fb":

    if config["domain_name"] == "point_mass_maze":
        config["discount"] = 0.99
        config["z_dimension"] = 100

    agent = FB(
        observation_length=observation_length,
        action_length=action_length,
        preprocessor_hidden_dimension=config["preprocessor_hidden_dimension"],
        preprocessor_output_dimension=config["preprocessor_output_dimension"],
        preprocessor_hidden_layers=config["preprocessor_hidden_layers"],
        forward_hidden_dimension=config["forward_hidden_dimension"],
        forward_hidden_layers=config["forward_hidden_layers"],
        forward_number_of_features=config["forward_number_of_features"],
        backward_hidden_dimension=config["backward_hidden_dimension"],
        backward_hidden_layers=config["backward_hidden_layers"],
        actor_hidden_dimension=config["actor_hidden_dimension"],
        actor_hidden_layers=config["actor_hidden_layers"],
        preprocessor_activation=config["preprocessor_activation"],
        forward_activation=config["forward_activation"],
        backward_activation=config["backward_activation"],
        actor_activation=config["actor_activation"],
        z_dimension=config["z_dimension"],
        critic_learning_rate=config["critic_learning_rate"],
        actor_learning_rate=config["actor_learning_rate"],
        learning_rate_coefficient=config["learning_rate_coefficient"],
        orthonormalisation_coefficient=config["orthonormalisation_coefficient"],
        discount=config["discount"],
        batch_size=config["batch_size"],
        z_mix_ratio=config["z_mix_ratio"],
        gaussian_actor=config["gaussian_actor"],
        std_dev_clip=config["std_dev_clip"],
        std_dev_schedule=config["std_dev_schedule"],
        tau=config["tau"],
        device=config["device"],
        name=config["name"],
    )

    replay_buffer = FBReplayBuffer(
        reward_constructor=reward_constructor,
        dataset_path=dataset_path,
        transitions=config["dataset_transitions"],
        relabel=relabel,
        task=config["train_task"],
        device=config["device"],
        discount=config["discount"],
        action_condition=config["action_condition"],
    )

    z_inference_steps = config["z_inference_steps"]

elif config["algorithm"] == "soft_fb":

    if config["domain_name"] == "point_mass_maze":
        config["discount"] = 0.99
        config["z_dimension"] = 100

    agent = SoftFB(
        observation_length=observation_length,
        action_length=action_length,
        preprocessor_hidden_dimension=config["preprocessor_hidden_dimension"],
        preprocessor_output_dimension=config["preprocessor_output_dimension"],
        preprocessor_hidden_layers=config["preprocessor_hidden_layers"],
        forward_hidden_dimension=config["forward_hidden_dimension"],
        forward_hidden_layers=config["forward_hidden_layers"],
        forward_number_of_features=config["forward_number_of_features"],
        backward_hidden_dimension=config["backward_hidden_dimension"],
        backward_hidden_layers=config["backward_hidden_layers"],
        actor_hidden_dimension=config["actor_hidden_dimension"],
        actor_hidden_layers=config["actor_hidden_layers"],
        preprocessor_activation=config["preprocessor_activation"],
        forward_activation=config["forward_activation"],
        backward_activation=config["backward_activation"],
        actor_activation=config["actor_activation"],
        z_dimension=config["z_dimension"],
        critic_learning_rate=config["critic_learning_rate"],
        entropy_critic_learning_rate=config["entropy_critic_learning_rate"],
        actor_learning_rate=config["actor_learning_rate"],
        learning_rate_coefficient=config["learning_rate_coefficient"],
        orthonormalisation_coefficient=config["orthonormalisation_coefficient"],
        discount=config["discount"],
        batch_size=config["batch_size"],
        z_mix_ratio=config["z_mix_ratio"],
        gaussian_actor=config["gaussian_actor"],
        std_dev_clip=config["std_dev_clip"],
        std_dev_schedule=config["std_dev_schedule"],
        tau=config["tau"],
        q_aggregation=config["q_aggregation"],
        eval_z_norm=config["eval_z_norm"],
        z_radius_dist=config["z_radius_dist"],
        device=config["device"],
        name=config["name"],
    )

    replay_buffer = FBReplayBuffer(
        reward_constructor=reward_constructor,
        dataset_path=dataset_path,
        transitions=config["dataset_transitions"],
        relabel=relabel,
        task=config["train_task"],
        device=config["device"],
        discount=config["discount"],
        action_condition=config["action_condition"],
    )

    z_inference_steps = config["z_inference_steps"]

else:
    raise NotImplementedError(f"Algorithm {config['algorithm']} not implemented")

workspace = OfflineRLWorkspace(
    reward_constructor=reward_constructor,
    learning_steps=config["learning_steps"],
    eval_frequency=config["eval_frequency"],
    eval_rollouts=config["eval_rollouts"],
    z_inference_steps=z_inference_steps,
    eval_seed=config["eval_seed"],
    wandb_logging=config["wandb_logging"],
    device=config["device"],
)

if __name__ == "__main__":
    run_name = config["run_name"] or (
        f"{config['domain_name']}-{config['exploration_algorithm']}-seed{config['seed']}-"
        f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    )
    run_dir = RunDir.create(
        Path(config["runs_dir"]) / config["algorithm"] / run_name,
        kind=f"train/{config['algorithm']}",
        config={**config, "dataset_path": str(dataset_path)},
    )
    workspace.train(
        agent=agent,
        tasks=config["eval_tasks"],
        agent_config=config,
        replay_buffer=replay_buffer,
        run_dir=run_dir,
    )
