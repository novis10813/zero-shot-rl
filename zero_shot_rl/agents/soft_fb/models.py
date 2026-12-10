"""Models used by the Soft Forward-Backward agent."""

import math
from typing import Tuple

import torch

from zero_shot_rl.agents.base import AbstractMLP
from zero_shot_rl.agents.fb.base import AbstractPreprocessor, ActorModel


def rescale_eval_z(z: torch.Tensor, eval_z_norm: float) -> torch.Tensor:
    """Rescales sqrt(d)-normalised z (||z|| > 1) to eval_z_norm; leaves unit-ball z intact."""
    norms = z.norm(dim=-1, keepdim=True)
    needs_rescale = norms > (1.0 + 1e-4)
    if not needs_rescale.any():
        return z
    unit_z = torch.nn.functional.normalize(z, dim=-1)
    return torch.where(needs_rescale, eval_z_norm * unit_z, z)


class EntropyCritic(torch.nn.Module):
    """Twin scalar Q_H(s, a, z) critic estimating discounted future policy entropy."""

    def __init__(
        self,
        observation_length: int,
        action_length: int,
        preprocessor_hidden_dimension: int,
        preprocessor_feature_space_dimension: int,
        preprocessor_hidden_layers: int,
        preprocessor_activation: str,
        number_of_features: int,
        z_dimension: int,
        hidden_dimension: int,
        hidden_layers: int,
        activation: str,
        device: torch.device,
    ):
        super().__init__()
        self.obs_action_preprocessor = AbstractPreprocessor(
            observation_length=observation_length,
            concatenated_variable_length=action_length,
            hidden_dimension=preprocessor_hidden_dimension,
            feature_space_dimension=preprocessor_feature_space_dimension,
            hidden_layers=preprocessor_hidden_layers,
            device=device,
            activation=preprocessor_activation,
        )
        self.obs_z_preprocessor = AbstractPreprocessor(
            observation_length=observation_length,
            concatenated_variable_length=z_dimension,
            hidden_dimension=preprocessor_hidden_dimension,
            feature_space_dimension=preprocessor_feature_space_dimension,
            hidden_layers=preprocessor_hidden_layers,
            device=device,
            activation=preprocessor_activation,
        )
        input_dim = preprocessor_feature_space_dimension * number_of_features
        self.Q1 = AbstractMLP(
            input_dimension=input_dim,
            output_dimension=1,
            hidden_dimension=hidden_dimension,
            hidden_layers=hidden_layers,
            activation=activation,
            device=device,
        )
        self.Q2 = AbstractMLP(
            input_dimension=input_dim,
            output_dimension=1,
            hidden_dimension=hidden_dimension,
            hidden_layers=hidden_layers,
            activation=activation,
            device=device,
        )

    def forward(
        self, observation: torch.Tensor, action: torch.Tensor, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns twin scalar entropy Q-values of shape [batch_size]."""
        obs_action_embedding = self.obs_action_preprocessor(
            torch.cat([observation, action], dim=-1)
        )
        obs_z_embedding = self.obs_z_preprocessor(
            torch.cat([observation, z], dim=-1)
        )
        h = torch.cat([obs_action_embedding, obs_z_embedding], dim=-1)
        return self.Q1.trunk(h).squeeze(-1), self.Q2.trunk(h).squeeze(-1)


class SoftActorModel(ActorModel):
    """ActorModel that rescales sqrt(d)-normalised test-time z to eval_z_norm."""

    def __init__(self, *args, eval_z_norm: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.eval_z_norm = eval_z_norm

    def forward(
        self,
        observation: torch.Tensor,
        z: torch.Tensor,
        std: float,
        sample: bool = False,
    ) -> Tuple[torch.Tensor, torch.distributions.Distribution]:
        z_rescaled = rescale_eval_z(z, self.eval_z_norm)
        return super().forward(observation, z_rescaled, std, sample=sample)

    def sample_with_log_prob(
        self,
        observation: torch.Tensor,
        z: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.distributions.Distribution]:
        """Samples action via pre-tanh Gaussian and computes exact squashed log-prob."""
        z_rescaled = rescale_eval_z(z, self.eval_z_norm)
        obs_embedding = self.obs_preprocessor(observation)
        obs_z_embedding = self.obs_z_preprocessor(
            torch.cat([observation, z_rescaled], dim=-1)
        )
        h = torch.cat([obs_embedding, obs_z_embedding], dim=-1)
        action_dist = self.actor(h)

        u = action_dist.base_dist.rsample()
        action = torch.tanh(u)
        log_prob = (
            action_dist.base_dist.log_prob(u)
            - 2.0 * (math.log(2.0) - u - torch.nn.functional.softplus(-2.0 * u))
        ).sum(-1)
        return action, log_prob, action_dist
