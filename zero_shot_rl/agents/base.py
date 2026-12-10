# pylint: disable=W0212

"""Module for holding abstract base classes for all agents."""

import abc
import functools
import importlib
import numpy as np
import torch
import dataclasses
from tqdm import tqdm
from loguru import logger
from copy import deepcopy
from pathlib import Path
from typing import Tuple, Optional, Dict

from zero_shot_rl.agents.utils import TruncatedNormal, SquashedNormal
from zero_shot_rl.envs.rewards import RewardFunctionConstructor


def _to_plain(value):
    """Converts constructor arguments to types torch.load(weights_only=True) accepts."""
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _to_plain(v) for k, v in value.items()}
    return value


class AbstractAgent(torch.nn.Module, metaclass=abc.ABCMeta):
    """Abstract base class for all agents."""

    def __init_subclass__(cls, **kwargs):
        """Records the keyword arguments of the outermost constructor, so save() can
        store them next to the weights and load_agent() can rebuild the agent."""
        super().__init_subclass__(**kwargs)
        init = cls.__init__

        @functools.wraps(init)
        def recording_init(self, *args, **init_kwargs):
            if args:
                raise TypeError(f"{cls.__name__} takes keyword arguments only")
            init(self, **init_kwargs)
            if type(self) is cls:
                self._init_kwargs = _to_plain(init_kwargs)

        cls.__init__ = recording_init

    def __init__(
        self,
        observation_length: int,
        action_length: int,
        name: str,
    ):
        super().__init__()
        self._observation_dimension = observation_length
        self._action_dimension = action_length
        self._name = name

    @property
    def observation_length(self) -> int:
        """Length of observation space used as input to agent."""
        return self._observation_dimension

    @property
    def action_length(self) -> int:
        """Length of action space used as input to agent."""
        return self._action_dimension

    @property
    def name(self) -> str:
        """
        Agent name.
        """
        return self._name

    @abc.abstractmethod
    def act(self, *args, **kwargs) -> torch.Tensor:
        """
        Returns an action for a given input.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def update(self, *args, **kwargs) -> Dict:
        """
        Updates parameters of model.
        """
        raise NotImplementedError

    def save(self, dir_path: Path) -> Path:
        """
        Saves the agent's class, constructor arguments and state_dict (no optimiser
        state) to <name>.pt. Load it with load_agent().
        """
        dir_path.mkdir(exist_ok=True)
        save_path = dir_path / Path(str(self._name) + ".pt")
        torch.save(
            {
                "class": f"{type(self).__module__}.{type(self).__qualname__}",
                "init_kwargs": self._init_kwargs,
                "state_dict": self.state_dict(),
            },
            save_path,
        )

        return save_path

    @abc.abstractmethod
    def load(self, filepath: Path):
        pass


# Checkpoints written before agents/ moved into the package store "agents.<...>" class paths.
_LEGACY_MODULE_PREFIXES = {"agents.": "zero_shot_rl.agents."}


def _resolve_class_path(class_path: str) -> str:
    for old, new in _LEGACY_MODULE_PREFIXES.items():
        if class_path.startswith(old):
            return new + class_path[len(old):]
    return class_path


def load_agent(path: Path, device: torch.device) -> AbstractAgent:
    """Rebuilds an agent saved by AbstractAgent.save() on the given device."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    module_name, _, class_name = _resolve_class_path(checkpoint["class"]).rpartition(".")
    agent_class = getattr(importlib.import_module(module_name), class_name)
    init_kwargs = dict(checkpoint["init_kwargs"])
    if "device" in init_kwargs:
        init_kwargs["device"] = device
    agent = agent_class(**init_kwargs)
    agent.load_state_dict(checkpoint["state_dict"])

    return agent


class AbstractMLP(torch.nn.Module, metaclass=abc.ABCMeta):
    """Abstract base class for all feedforward networks."""

    def __init__(
        self,
        input_dimension: int,
        output_dimension: int,
        hidden_dimension: int,
        hidden_layers: int,
        activation: str,
        device: torch.device,
        preprocessor: bool = False,
        layernorm: bool = False,
    ):
        self._input_dimension = input_dimension
        self._output_dimension = output_dimension
        self._hidden_dimension = hidden_dimension
        self._hidden_layers = hidden_layers
        self._activation = activation
        self.device = device
        self._preprocessor = preprocessor
        self._layernorm = layernorm

        super().__init__()
        self.trunk = self._build()

    def _build(self) -> torch.nn.Sequential:
        """
        Creates MLP trunk.
        """
        if self.hidden_layers == 0:
            function = [torch.nn.Linear(self.input_dimension, self.output_dimension)]
        else:
            # first layer
            # ICLR paper uses layer norm and tanh for first layer of every network
            if self._layernorm:
                function = [
                    torch.nn.Linear(self.input_dimension, self.hidden_dimension),
                    torch.nn.LayerNorm(self.hidden_dimension),
                    torch.nn.Tanh(),
                ]
            else:
                function = [
                    torch.nn.Linear(self.input_dimension, self.hidden_dimension),
                    self.activation,
                ]

            # hidden layers
            for _ in range(self.hidden_layers - 1):
                function += [
                    torch.nn.Linear(self.hidden_dimension, self.hidden_dimension),
                    self.activation,
                ]

            # last layer
            function.append(
                torch.nn.Linear(self.hidden_dimension, self.output_dimension)
            )

        # add non-linearity to last layer for preprocessor
        if self.preprocessor:
            function.append(self.activation)

        trunk = torch.nn.Sequential(*function).to(self.device)

        return trunk

    @property
    def input_dimension(self) -> int:
        return self._input_dimension

    @property
    def output_dimension(self) -> int:
        return self._output_dimension

    @property
    def hidden_dimension(self) -> int:
        return self._hidden_dimension

    @property
    def hidden_layers(self) -> int:
        return self._hidden_layers

    @property
    def activation(self) -> torch.nn:
        if self._activation == "relu":
            return torch.nn.ReLU()
        else:
            raise NotImplementedError(f"{self._activation} not implemented.")

    @property
    def preprocessor(self) -> bool:
        return self._preprocessor


class AbstractActor(AbstractMLP, metaclass=abc.ABCMeta):
    """Abstract actor that selects action given input."""

    def __init__(
        self,
        observation_length: int,
        action_length: int,
        hidden_dimension: int,
        hidden_layers: int,
        activation: str,
        device: torch.device,
    ):
        super().__init__(
            input_dimension=observation_length,
            output_dimension=action_length,
            hidden_dimension=hidden_dimension,
            hidden_layers=hidden_layers,
            activation=activation,
            device=device,
            layernorm=True,
        )

    def forward(
        self, observation: torch.Tensor, std: float
    ) -> torch.distributions.Distribution:
        """
        Passes input through network to predict action
        Args:
            observation: obs tensor of shape [batch_dim, input_length]
            std: standard deviation of action distribution
        Returns:
            action: action tensor of shape [batch_dim, action_length]
        """
        if observation.shape[-1] != self.input_dimension:
            raise ValueError(
                f"Input shape {observation.shape} does not "
                f"match input dimension {self.input_dimension}"
            )

        mu = self.trunk(observation)  # pylint: disable=E1102
        mu = torch.tanh(mu)
        std = torch.ones_like(mu) * std

        dist = TruncatedNormal(mu, std)

        return dist


class AbstractGaussianActor(AbstractMLP, metaclass=abc.ABCMeta):
    """Abstract gaussian actor that selects action given input."""

    def __init__(
        self,
        observation_length: int,
        action_length: int,
        hidden_dimension: int,
        hidden_layers: int,
        activation: str,
        device: torch.device,
        log_std_bounds: Tuple[float] = (-5.0, 2.0),
    ):

        self.log_std_min = log_std_bounds[0]
        self.log_std_max = log_std_bounds[1]

        super().__init__(
            input_dimension=observation_length,
            output_dimension=action_length * 2,
            hidden_dimension=hidden_dimension,
            hidden_layers=hidden_layers,
            activation=activation,
            device=device,
            layernorm=False,
        )

    def forward(self, observation: torch.Tensor):
        """
        Takes observation and returns squashed normal distribution over action space.
        Args:
            observation: tensor of shape [batch_dim, observation_length]

        Returns:
            dist: SquashedNormal (multivariate Gaussian) dist over action space.

        """
        mu, log_std = self.trunk(observation).chunk(2, dim=-1)  # pylint: disable=E1102
        # output = self.trunk(observation)

        log_std = torch.tanh(log_std)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (
            log_std + 1
        )
        std = log_std.exp()
        dist = SquashedNormal(mu, std)

        return dist


@dataclasses.dataclass
class Batch:
    """
    Dataclass for batches of offline data.

    Args:
        observations: observations from current step in trajectory
        next_observations: observations from next step in trajectory
        other_observations: observations from anywhere in the dataset
        future_observations: observations from an arbitrary *future* step in trajectory
        discounts: future state discounts
        actions: actions from current step in trajectory
        rewards: rewards from transition
        not_dones: not done flags from transition
        physics: dm_control physics parameters
        goals: goal at current step in trajectory
        next_goals: goal at current step in trajectory
        future_goals: goals from an arbitrary *future* step in trajectory
        gciql_goals: goals for GC-IQL
    """

    observations: torch.Tensor
    next_observations: torch.Tensor
    discounts: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    not_dones: torch.Tensor
    other_observations: Optional[torch.Tensor] = None
    future_observations: Optional[torch.Tensor] = None
    physics: Optional[torch.Tensor] = None
    goals: Optional[torch.Tensor] = None
    next_goals: Optional[torch.Tensor] = None
    future_goals: Optional[torch.Tensor] = None
    gciql_goals: Optional[torch.Tensor] = None


class AbstractReplayBuffer(metaclass=abc.ABCMeta):
    """
    Abstract replay buffer class for storing
    transitions from an environment.
    """

    def __init__(self, device: torch.device):
        self.device = device

    @abc.abstractmethod
    def add(self, *args, **kwargs):
        raise NotImplementedError

    @abc.abstractmethod
    def sample(self, batch_size: int) -> Dict:
        raise NotImplementedError


class AbstractOfflineReplayBuffer(AbstractReplayBuffer, metaclass=abc.ABCMeta):
    """
    Abstract replay buffer class for storing
    transitions from an environment.
    """

    def __init__(self, device: torch.device, transitions: int):
        super().__init__(device)

        self._transitions = transitions
        self.storage = NotImplementedError("Storage not implemented in base class.")

    @abc.abstractmethod
    def load_offline_dataset(
        self,
        *args,
        **kwargs,
    ) -> None:
        raise NotImplementedError

    @property
    def transitions(self) -> int:
        """Number of transitions to sample into buffer from dataset."""
        return self._transitions


class OfflineReplayBuffer(AbstractOfflineReplayBuffer):
    """Forward backward replay buffer."""

    def __init__(
        self,
        reward_constructor: RewardFunctionConstructor,
        dataset_path: Path,
        discount: float,
        device: torch.device,
        task: str,
        relabel: bool = True,
        transitions: int = None,
        action_condition: dict = None,
        future: float = 0.99,
        p_random_goal: float = 0.3,
        p_traj_goal: float = 0.5,
        p_currgoal_goal: float = 0.2,
    ):
        super().__init__(device=device, transitions=transitions)

        self._discount = discount
        self._p_random_goal = p_random_goal
        self._p_traj_goal = p_traj_goal
        self._p_currgoal_goal = p_currgoal_goal
        self._future = future
        self.storage = {}

        # load dataset on init
        self.load_offline_dataset(
            reward_constructor=reward_constructor,
            dataset_path=dataset_path,
            relabel=relabel,
            task=task,
            action_condition=action_condition,
        )

    def load_offline_dataset(
        self,
        reward_constructor: RewardFunctionConstructor,
        dataset_path: Path,
        relabel: bool = True,
        task: str = None,
        action_condition: dict = None,
    ) -> None:
        """
        Load the offline dataset into the replay buffer.
        Args:
            reward_constructor: DMC environments (used for relabeling)
            dataset_path: path to the dataset
            relabel: whether to relabel the dataset
            task: task for reward relabeling
            action_condition: dict (action index: action value), we assume the
                            action index must always be higher than action value
        Returns:
            None
        """

        # load offline dataset in the form of episode paths
        episodes = np.load(dataset_path, allow_pickle=True)
        episodes = dict(episodes)

        observations = []
        actions = []
        rewards = []
        next_observations = []
        future_observations = []
        future_goals = []
        gciql_goals = []
        discounts = []
        not_dones = []
        physics = []

        # load the episodes
        for _, episode in tqdm(episodes.items(), desc="Loading episodes from buffer"):

            episode = episode.item()

            # relabel the episode
            if relabel:
                episode = self._relabel_episode(reward_constructor, episode, task)

            # store in lists
            observations.append(
                torch.as_tensor(episode["observation"][:-1], device=self.device)
            )
            actions.append(torch.as_tensor(episode["action"][1:], device=self.device))
            rewards.append(torch.as_tensor(episode["reward"][1:], device=self.device))
            next_observations.append(
                torch.as_tensor(episode["observation"][1:], device=self.device)
            )
            discounts.append(
                torch.as_tensor(
                    episode["discount"][1:] * self._discount, device=self.device
                )
            )
            physics.append(np.array(episode["physics"][:-1]))
            # hack the dones (we know last transition is terminal)
            not_done = torch.ones_like(
                torch.tensor(episode["reward"]), device=self.device
            )
            not_done[-1] = 0
            not_dones.append(not_done)

            # future observations
            # for each obs we randomly select an observation from the
            # future of the trajectory according to a geometric dist
            future_idxs = np.arange(len(episode["observation"]) - 1)
            future_idxs = future_idxs + np.random.geometric(
                p=(1 - self._future), size=len(episode["observation"]) - 1
            )
            future_idxs = np.clip(
                future_idxs, 0, len(episode["observation"]) - 2
            )  # 999
            future_observations.append(
                torch.as_tensor(
                    episode["observation"][future_idxs],
                    device=self.device,
                )
            )
            future_goals.append(
                torch.as_tensor(
                    episode["observation"][future_idxs],
                    device=self.device,
                ),
            )

            # get gciql goals
            random_goal_idxs = np.random.randint(
                0, len(episode["observation"]) - 1, len(episode["observation"]) - 1
            )
            current_goal_idxs = np.arange(len(episode["observation"]) - 1)
            probs = np.random.random(len(episode["observation"]) - 1)
            gciql_goal_idxs = np.where(
                probs < self._p_traj_goal,
                future_idxs,
                np.where(
                    probs < (self._p_traj_goal + self._p_random_goal),
                    random_goal_idxs,
                    current_goal_idxs,
                ),
            )
            gciql_goals.append(
                torch.as_tensor(
                    episode["observation"][:-1][gciql_goal_idxs], device=self.device
                )
            )

        # the below creates a "local" random number generator with fixed seed that
        # always subsamples the same transitions from the dataset, even if the
        # global seed is changed
        rng = np.random.default_rng(42)
        dataset_length = sum(len(obs) for obs in observations)

        if self.transitions is None:
            logger.info(
                f"Sampling {dataset_length} transitions from"
                f" dataset of length {dataset_length}"
            )
            sample_indices = rng.choice(dataset_length, dataset_length, replace=False)
        else:
            logger.info(
                f"Sampling {self.transitions} transitions from"
                f" dataset of length {dataset_length}"
            )
            sample_indices = rng.choice(dataset_length, self.transitions, replace=False)

        # concatenate into storage
        self.storage["observations"] = torch.cat(observations)[sample_indices]
        self.storage["actions"] = torch.cat(actions)[sample_indices]
        self.storage["rewards"] = torch.cat(rewards)[sample_indices]
        self.storage["next_observations"] = torch.cat(next_observations)[sample_indices]
        self.storage["gciql_goals"] = torch.cat(gciql_goals)[sample_indices]
        self.storage["future_goals"] = torch.cat(future_goals)[sample_indices]
        self.storage["discounts"] = torch.cat(discounts)[sample_indices]
        self.storage["physics"] = np.concatenate(physics)[sample_indices]
        self.storage["not_dones"] = torch.cat(not_dones)[sample_indices]

        # hilp future obs resampling
        # with probability self._random_goal we replace the future observation
        # with a random observation from the dataset
        future_observations = torch.cat(future_observations)
        if self._p_random_goal > 0:
            random_observations_idxs = torch.randperm(torch.cat(observations).shape[0])
            random_observations = torch.cat(observations)[random_observations_idxs]
            future_observations = torch.where(
                (
                    torch.rand(size=(future_observations.shape[0],), device=self.device)
                    < self._p_random_goal
                ).unsqueeze(-1),
                random_observations,
                future_observations,
            )

        self.storage["future_observations"] = future_observations[sample_indices]

        # sub sample only the transitions that satisfy the action condition
        if action_condition is not None:
            for key, value in action_condition.items():
                action_condition_idxs = (
                    torch.where(self.storage["actions"][:, key] > value)[0]
                    .detach()
                    .cpu()
                    .numpy()
                )
                break

            self.storage["observations"] = self.storage["observations"][
                action_condition_idxs
            ]
            self.storage["actions"] = self.storage["actions"][action_condition_idxs]
            self.storage["rewards"] = self.storage["rewards"][action_condition_idxs]
            self.storage["next_observations"] = self.storage["next_observations"][
                action_condition_idxs
            ]
            self.storage["discounts"] = self.storage["discounts"][action_condition_idxs]
            self.storage["physics"] = self.storage["physics"][action_condition_idxs]
            self.storage["not_dones"] = self.storage["not_dones"][action_condition_idxs]

    @staticmethod
    def _relabel_episode(
        reward_constructor: RewardFunctionConstructor,
        episode: Dict[str, np.ndarray],
        task: str,
    ) -> np.array:
        """
        Takes episode data and relabels rewards w.r.t. the task.
        Args:
            reward_constructor: DMC environments (used for relabeling)
            episode: episode data
            task: task for reward relabeling
        Returns
            episode: the relabeled episode
        """

        env = reward_constructor._env
        task_idx = reward_constructor.task_names.index(task)
        episode = deepcopy(episode)

        rewards = []
        states = episode["physics"]

        # cycle through the states and relabel
        for i in range(states.shape[0]):
            with env.physics.reset_context():
                env.physics.set_state(states[i])
            task_rewards = reward_constructor(env.physics)
            reward = np.full((1,), task_rewards[task_idx], dtype=np.float32)
            rewards.append(reward)

        episode["reward"] = np.array(rewards, dtype=np.float32)

        return episode

    def sample(self, batch_size: int) -> Batch:
        """
        Samples OfflineBatch from the replay buffer.
        Args:
            batch_size: the batch size
        Returns:
            Batch: the batch of transitions
        """

        if len(self.storage) == 0:
            raise RuntimeError("The replay buffer is empty.")

        batch_indices = torch.randint(
            0, len(self.storage["observations"]), (batch_size,)
        )

        return Batch(
            observations=self.storage["observations"][batch_indices],
            actions=self.storage["actions"][batch_indices],
            rewards=self.storage["rewards"][batch_indices],
            next_observations=self.storage["next_observations"][batch_indices],
            future_observations=self.storage["future_observations"][batch_indices],
            discounts=self.storage["discounts"][batch_indices],
            not_dones=self.storage["not_dones"][batch_indices],
            physics=self.storage["physics"][batch_indices],
            future_goals=self.storage["future_goals"][batch_indices],
            gciql_goals=self.storage["gciql_goals"][batch_indices],
        )

    def add(self, *args, **kwargs):
        pass


class AbstractWorkspace(metaclass=abc.ABCMeta):
    """
    Abstract workspace for training and evaluating agents
    in an environment.
    """

    def __init__(self, env, reward_functions):
        self.env = env
        self.reward_functions = reward_functions

    @abc.abstractmethod
    def train(self, *args, **kwargs):
        raise NotImplementedError

    @abc.abstractmethod
    def eval(self, *args, **kwargs):
        raise NotImplementedError
