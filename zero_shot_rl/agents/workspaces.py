"""Workspace that trains and evaluates FB-family agents on an offline dataset."""

import wandb
import torch
from os import makedirs
from loguru import logger
from tqdm import tqdm
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from scipy import stats

from zero_shot_rl.envs.rewards import RewardFunctionConstructor
from zero_shot_rl.envs.dmc_tasks.point_mass_maze import GOALS as point_mass_maze_goals

from zero_shot_rl.agents.base import AbstractWorkspace
from zero_shot_rl.agents.fb.agent import FB
from zero_shot_rl.agents.fb.replay_buffer import FBReplayBuffer


class OfflineRLWorkspace(AbstractWorkspace):
    """
    Trains/evals/rollouts an offline RL agent given
    """

    def __init__(
        self,
        reward_constructor: RewardFunctionConstructor,
        learning_steps: int,
        model_dir: Path,
        eval_frequency: int,
        eval_rollouts: int,
        wandb_logging: bool,
        device: torch.device,
        z_inference_steps: Optional[int] = None,  # FB only
        train_std: Optional[float] = None,  # FB only
        eval_std: Optional[float] = None,  # FB only
    ):
        super().__init__(
            env=reward_constructor._env,
            reward_functions=reward_constructor.reward_functions,
        )

        self.eval_frequency = eval_frequency  # how frequently to eval
        self.eval_rollouts = eval_rollouts  # how many rollouts per eval step
        self.model_dir = model_dir
        self.learning_steps = learning_steps
        self.z_inference_steps = z_inference_steps
        self.train_std = train_std
        self.eval_std = eval_std
        self.observations_z = None
        self.rewards_z = None
        self.wandb_logging = wandb_logging
        self.domain_name = reward_constructor.domain_name
        self.device = device

    def train(
        self,
        agent: FB,
        tasks: List[str],
        agent_config: Dict,
        replay_buffer: FBReplayBuffer,
    ) -> None:
        """
        Trains an offline RL algorithm on one task.
        """
        if self.wandb_logging:
            run = wandb.init(
                config=agent_config,
                tags=[agent.name],
                reinit=True,
            )
            model_path = self.model_dir / run.name
            makedirs(str(model_path))

        else:
            date = datetime.today().strftime("%Y-%m-%d-%H-%M-%S")
            model_path = self.model_dir / f"local-run-{date}"
            makedirs(str(model_path))

        logger.info(f"Training {agent.name}.")
        # sample set transitions for z inference
        if isinstance(agent, FB):
            if self.domain_name == "point_mass_maze":
                self.goal_states = {}
                for task, goal_state in point_mass_maze_goals.items():
                    self.goal_states[task] = torch.tensor(
                        goal_state, dtype=torch.float32, device=self.device
                    ).unsqueeze(0)
            else:
                (
                    self.observations_z,
                    self.rewards_z,
                ) = replay_buffer.sample_task_inference_transitions(
                    inference_steps=self.z_inference_steps
                )

        for i in tqdm(range(self.learning_steps + 1)):

            batch = replay_buffer.sample(agent.batch_size)
            train_metrics = agent.update(batch=batch, step=i)

            eval_metrics = {}

            if i % self.eval_frequency == 0:
                eval_metrics = self.eval(agent=agent, tasks=tasks)
                logger.info(
                    f"Step {i} eval: "
                    + ", ".join(f"{k}={v:.3f}" for k, v in eval_metrics.items())
                )

                # keep the model of every evaluation: reports pick one training step
                # for all seeds (analysis.table6_aggregate), which is not the best step
                # of each seed
                agent._name = i  # pylint: disable=protected-access
                saved_path = agent.save(model_path)
                logger.info(f"Model of step {i} saved at {saved_path}.")

                agent.train()

            metrics = {**train_metrics, **eval_metrics}

            if self.wandb_logging:
                run.log(metrics)

        if self.wandb_logging:
            run.finish()

    def eval(
        self,
        agent: FB,
        tasks: List[str],
    ) -> Dict[str, float]:
        """
        Performs eval rollouts.
        Args:
            agent: agent to evaluate
            tasks: tasks to evaluate on
        Returns:
            metrics: dict of metrics
        """

        if isinstance(agent, FB):
            zs = {}
            if self.domain_name == "point_mass_maze":
                for task, goal_state in self.goal_states.items():
                    zs[task] = agent.infer_z(goal_state)
            else:
                for task, rewards in self.rewards_z.items():
                    zs[task] = agent.infer_z(self.observations_z, rewards)

            agent.std_dev_schedule = self.eval_std

        logger.info("Performing eval rollouts.")
        eval_rewards = {}
        agent.eval()
        for _ in tqdm(range(self.eval_rollouts)):

            for task in tasks:
                task_rewards = 0.0

                timestep = self.env.reset()
                while not timestep.last():
                    action, _ = agent.act(
                        timestep.observation["observations"],
                        task=zs[task],
                        step=None,
                        sample=False,
                    )
                    timestep = self.env.step(action)
                    task_rewards += self.reward_functions[task](self.env.physics)

                if task not in eval_rewards:
                    eval_rewards[task] = []
                eval_rewards[task].append(task_rewards)

        # average over rollouts for metrics
        metrics = {}
        mean_task_performance = 0.0
        for task, rewards in eval_rewards.items():
            mean_task_reward = stats.trim_mean(rewards, 0.25)  # IQM
            metrics[f"eval/{task}/episode_reward_iqm"] = mean_task_reward
            mean_task_performance += mean_task_reward

        # log mean task performance
        metrics["eval/task_reward_iqm"] = mean_task_performance / len(tasks)

        if isinstance(agent, FB):
            agent.std_dev_schedule = self.train_std

        return metrics
