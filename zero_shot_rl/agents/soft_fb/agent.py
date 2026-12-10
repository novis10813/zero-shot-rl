"""Module defining the Implicit Soft Forward-Backward (Soft FB) agent."""

from pathlib import Path
from typing import Dict

import numpy as np
import torch

from zero_shot_rl.agents.base import AbstractAgent, Batch
from zero_shot_rl.agents.fb.agent import FB
from zero_shot_rl.agents.fb.models import ForwardBackwardRepresentation
from zero_shot_rl.agents.soft_fb.models import EntropyCritic, SoftActorModel, rescale_eval_z


class SoftFB(FB):
    """Implicit Soft Forward-Backward agent (Bagatella et al., 2026, Section 4)."""

    def __init__(
        self,
        observation_length: int,
        action_length: int,
        preprocessor_hidden_dimension: int,
        preprocessor_output_dimension: int,
        preprocessor_hidden_layers: int,
        preprocessor_activation: str,
        z_dimension: int,
        forward_hidden_dimension: int,
        forward_hidden_layers: int,
        forward_number_of_features: int,
        backward_hidden_dimension: int,
        backward_hidden_layers: int,
        actor_hidden_dimension: int,
        actor_hidden_layers: int,
        forward_activation: str,
        backward_activation: str,
        actor_activation: str,
        actor_learning_rate: float,
        critic_learning_rate: float,
        entropy_critic_learning_rate: float,
        learning_rate_coefficient: float,
        orthonormalisation_coefficient: float,
        discount: float,
        batch_size: int,
        z_mix_ratio: float,
        gaussian_actor: bool,
        std_dev_clip: float,
        std_dev_schedule: str,
        tau: float,
        q_aggregation: str,
        eval_z_norm: float,
        z_radius_dist: str = "uniform_volume",
        device: torch.device = torch.device("cpu"),
        name: str = "soft_fb",
    ):
        AbstractAgent.__init__(
            self,
            observation_length=observation_length,
            action_length=action_length,
            name=name,
        )

        if q_aggregation not in ("mean", "min"):
            raise ValueError(f"q_aggregation must be 'mean' or 'min', got {q_aggregation}")
        if z_radius_dist not in ("uniform_volume", "uniform_radius"):
            raise ValueError(
                f"z_radius_dist must be 'uniform_volume' or 'uniform_radius', got {z_radius_dist}"
            )

        self.FB = ForwardBackwardRepresentation(
            observation_length=observation_length,
            action_length=action_length,
            preprocessor_hidden_dimension=preprocessor_hidden_dimension,
            preprocessor_feature_space_dimension=preprocessor_output_dimension,
            preprocessor_hidden_layers=preprocessor_hidden_layers,
            preprocessor_activation=preprocessor_activation,
            number_of_features=forward_number_of_features,
            z_dimension=z_dimension,
            forward_hidden_dimension=forward_hidden_dimension,
            forward_hidden_layers=forward_hidden_layers,
            backward_hidden_dimension=backward_hidden_dimension,
            backward_hidden_layers=backward_hidden_layers,
            forward_activation=forward_activation,
            backward_activation=backward_activation,
            orthonormalisation_coefficient=orthonormalisation_coefficient,
            discount=discount,
            device=device,
        )

        self.entropy_critic = EntropyCritic(
            observation_length=observation_length,
            action_length=action_length,
            preprocessor_hidden_dimension=preprocessor_hidden_dimension,
            preprocessor_feature_space_dimension=preprocessor_output_dimension,
            preprocessor_hidden_layers=preprocessor_hidden_layers,
            preprocessor_activation=preprocessor_activation,
            number_of_features=forward_number_of_features,
            z_dimension=z_dimension,
            hidden_dimension=forward_hidden_dimension,
            hidden_layers=forward_hidden_layers,
            activation=forward_activation,
            device=device,
        )
        self.entropy_critic_target = EntropyCritic(
            observation_length=observation_length,
            action_length=action_length,
            preprocessor_hidden_dimension=preprocessor_hidden_dimension,
            preprocessor_feature_space_dimension=preprocessor_output_dimension,
            preprocessor_hidden_layers=preprocessor_hidden_layers,
            preprocessor_activation=preprocessor_activation,
            number_of_features=forward_number_of_features,
            z_dimension=z_dimension,
            hidden_dimension=forward_hidden_dimension,
            hidden_layers=forward_hidden_layers,
            activation=forward_activation,
            device=device,
        )

        self.actor = SoftActorModel(
            observation_length=observation_length,
            action_length=action_length,
            preprocessor_hidden_dimension=preprocessor_hidden_dimension,
            preprocessor_feature_space_dimension=preprocessor_output_dimension,
            preprocessor_hidden_layers=preprocessor_hidden_layers,
            preprocessor_activation=preprocessor_activation,
            z_dimension=z_dimension,
            number_of_features=forward_number_of_features,
            actor_hidden_dimension=actor_hidden_dimension,
            actor_hidden_layers=actor_hidden_layers,
            actor_activation=actor_activation,
            gaussian_actor=gaussian_actor,
            std_dev_clip=std_dev_clip,
            eval_z_norm=eval_z_norm,
            device=device,
        )

        self.encoder = torch.nn.Identity()
        self.augmentation = torch.nn.Identity()

        # load weights into target networks
        self.FB.forward_representation_target.load_state_dict(
            self.FB.forward_representation.state_dict()
        )
        self.FB.backward_representation_target.load_state_dict(
            self.FB.backward_representation.state_dict()
        )
        self.entropy_critic_target.load_state_dict(self.entropy_critic.state_dict())

        # optimisers
        self.FB_optimizer = torch.optim.Adam(
            [
                {"params": self.FB.forward_representation.parameters()},
                {
                    "params": self.FB.backward_representation.parameters(),
                    "lr": critic_learning_rate * learning_rate_coefficient,
                },
            ],
            lr=critic_learning_rate,
        )
        self.entropy_critic_optimizer = torch.optim.Adam(
            self.entropy_critic.parameters(), lr=entropy_critic_learning_rate
        )
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=actor_learning_rate
        )

        self._device = device
        self.batch_size = batch_size
        self._z_mix_ratio = z_mix_ratio
        self._tau = tau
        self._z_dimension = z_dimension
        self.std_dev_schedule = std_dev_schedule
        self._q_aggregation = q_aggregation
        self._eval_z_norm = eval_z_norm
        self._z_radius_dist = z_radius_dist

    def _aggregate_q(self, q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
        if self._q_aggregation == "mean":
            return 0.5 * (q1 + q2)
        return torch.min(q1, q2)

    def _sample_radii(self, size: int) -> torch.Tensor:
        u = torch.rand(size, 1, dtype=torch.float32, device=self._device)
        if self._z_radius_dist == "uniform_volume":
            return u.pow(1.0 / self._z_dimension)
        return u

    def sample_z(self, size: int) -> torch.Tensor:
        """Samples z inside the unit ball using the configured radius distribution."""
        direction = torch.randn(
            size, self._z_dimension, dtype=torch.float32, device=self._device
        )
        direction = torch.nn.functional.normalize(direction, dim=1)
        radii = self._sample_radii(size)
        return radii * direction

    def update(self, batch: Batch, step: int) -> Dict[str, float]:
        """Updates F, B, entropy critic Q_H, actor, and target networks."""
        zs = self.sample_z(size=self.batch_size)
        perm = torch.randperm(self.batch_size)
        backward_input = batch.observations[perm]
        mix_indices = np.where(np.random.rand(self.batch_size) < self._z_mix_ratio)[0]
        if len(mix_indices) > 0:
            with torch.no_grad():
                mix_zs = self.FB.backward_representation(
                    backward_input[mix_indices]
                ).detach()
                radii = self._sample_radii(len(mix_indices))
                mix_zs = radii * torch.nn.functional.normalize(mix_zs, dim=1)
            zs[mix_indices] = mix_zs

        fb_metrics = self.update_fb(
            observations=batch.observations,
            next_observations=batch.next_observations,
            actions=batch.actions,
            discounts=batch.discounts,
            zs=zs,
            step=step,
        )

        qh_metrics = self.update_entropy_critic(
            observations=batch.observations,
            actions=batch.actions,
            next_observations=batch.next_observations,
            discounts=batch.discounts,
            zs=zs,
        )

        actor_metrics = self.update_actor(
            observation=batch.observations, z=zs, step=step
        )

        self.soft_update_params(
            network=self.FB.forward_representation,
            target_network=self.FB.forward_representation_target,
            tau=self._tau,
        )
        self.soft_update_params(
            network=self.FB.backward_representation,
            target_network=self.FB.backward_representation_target,
            tau=self._tau,
        )
        self.soft_update_params(
            network=self.entropy_critic,
            target_network=self.entropy_critic_target,
            tau=self._tau,
        )

        return {**fb_metrics, **qh_metrics, **actor_metrics}

    def _update_fb_inner(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        next_observations: torch.Tensor,
        discounts: torch.Tensor,
        zs: torch.Tensor,
        step: int,
    ):
        """FB measure loss (Eq. 7) with soft policy next action and twin aggregation."""
        with torch.no_grad():
            next_actions, _ = self.actor(next_observations, zs, std=0.0, sample=True)
            target_F1, target_F2 = self.FB.forward_representation_target(
                observation=next_observations, z=zs, action=next_actions
            )
            target_B = self.FB.backward_representation_target(
                observation=next_observations
            )
            target_M1 = torch.einsum("sd, td -> st", target_F1, target_B)
            target_M2 = torch.einsum("sd, td -> st", target_F2, target_B)
            target_M = self._aggregate_q(target_M1, target_M2)

        F1, F2 = self.FB.forward_representation(observations, actions, zs)
        B_next = self.FB.backward_representation(next_observations)

        M1_next = torch.einsum("sd, td -> st", F1, B_next)
        M2_next = torch.einsum("sd, td -> st", F2, B_next)

        eye = torch.eye(*M1_next.size(), device=self._device)
        off_diagonal = ~eye.bool()

        fb_off_diag_loss = 0.5 * sum(
            (M - discounts * target_M)[off_diagonal].pow(2).mean()
            for M in (M1_next, M2_next)
        )
        fb_diag_loss = -sum(M.diag().mean() for M in (M1_next, M2_next))
        fb_loss = fb_diag_loss + fb_off_diag_loss

        covariance = torch.matmul(B_next, B_next.T)
        ortho_loss_diag = -2 * covariance.diag().mean()
        ortho_loss_off_diag = covariance[off_diagonal].pow(2).mean()
        ortho_loss = self.FB.orthonormalisation_coefficient * (
            ortho_loss_diag + ortho_loss_off_diag
        )

        total_loss = fb_loss + ortho_loss
        metrics = {
            "train/forward_backward_total_loss": total_loss.item(),
            "train/forward_backward_fb_loss": fb_loss.item(),
            "train/forward_backward_fb_diag_loss": fb_diag_loss.item(),
            "train/forward_backward_fb_off_diag_loss": fb_off_diag_loss.item(),
            "train/ortho_diag_loss": ortho_loss_diag.item(),
            "train/ortho_off_diag_loss": ortho_loss_off_diag.item(),
            "train/target_M": target_M.mean().item(),
            "train/M": M1_next.mean().item(),
            "train/F": F1.mean().item(),
            "train/B": B_next.mean().item(),
        }
        return (
            total_loss,
            metrics,
            F1,
            F2,
            B_next,
            M1_next,
            M2_next,
            target_B,
            off_diagonal,
            0.0,
        )

    def update_entropy_critic(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        next_observations: torch.Tensor,
        discounts: torch.Tensor,
        zs: torch.Tensor,
    ) -> Dict[str, float]:
        """Updates twin entropy critic Q_H via TD objective (Eq. 8)."""
        with torch.no_grad():
            next_actions, next_log_prob, _ = self.actor.sample_with_log_prob(
                next_observations, zs
            )
            target_qh1, target_qh2 = self.entropy_critic_target(
                next_observations, next_actions, zs
            )
            target_qh = self._aggregate_q(target_qh1, target_qh2)
            target_value = discounts.squeeze(-1) * (target_qh - next_log_prob)

        qh1, qh2 = self.entropy_critic(observations, actions, zs)
        qh_loss = 0.5 * (
            torch.nn.functional.mse_loss(qh1, target_value)
            + torch.nn.functional.mse_loss(qh2, target_value)
        )

        self.entropy_critic_optimizer.zero_grad(set_to_none=True)
        qh_loss.backward()
        for param in self.entropy_critic.parameters():
            if param.grad is not None:
                param.grad.data.clamp_(-1, 1)
        self.entropy_critic_optimizer.step()

        return {
            "train/entropy_critic_loss": qh_loss.item(),
            "train/entropy_critic_qh": qh1.mean().item(),
            "train/entropy_critic_target": target_value.mean().item(),
        }

    def update_actor(
        self, observation: torch.Tensor, z: torch.Tensor, step: int
    ) -> Dict[str, float]:
        """Updates stochastic actor via soft policy KL objective (Eq. 10)."""
        action, log_prob, _ = self.actor.sample_with_log_prob(observation, z)

        F1, F2 = self.FB.forward_representation(
            observation=observation, z=z, action=action
        )
        Q_R1 = torch.einsum("sd, sd -> s", F1, z)
        Q_R2 = torch.einsum("sd, sd -> s", F2, z)
        Q_R = self._aggregate_q(Q_R1, Q_R2)

        qh1, qh2 = self.entropy_critic(observation, action, z)
        Q_H = self._aggregate_q(qh1, qh2)

        temperature = (1.0 - z.norm(dim=-1)).clamp(min=0.0)
        actor_loss = (temperature * (log_prob - Q_H) - Q_R).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        for param in self.actor.parameters():
            if param.grad is not None:
                param.grad.data.clamp_(-1, 1)
        self.actor_optimizer.step()

        return {
            "train/actor_loss": actor_loss.item(),
            "train/actor_Q": Q_R.mean().item(),
            "train/actor_Q_H": Q_H.mean().item(),
            "train/actor_log_prob": log_prob.mean().item(),
            "train/actor_temperature": temperature.mean().item(),
        }

    def predict_q(
        self, observation: torch.Tensor, z: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        """Predicts unregularized reward Q-value F(s, a, z)^T z with test-time z rescaling."""
        z_rescaled = rescale_eval_z(z, self._eval_z_norm)
        F1, F2 = self.FB.forward_representation(
            observation=observation, z=z_rescaled, action=action
        )
        Q1 = torch.einsum("sd, sd -> s", F1, z_rescaled)
        Q2 = torch.einsum("sd, sd -> s", F2, z_rescaled)
        return self._aggregate_q(Q1, Q2)

    def load(self, filepath: Path):
        """Loads model."""
        pass
