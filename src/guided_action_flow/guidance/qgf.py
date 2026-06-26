from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QGuidanceConfig:
    beta: float = 10.0
    grad_clip_norm: float | None = 1.0


def estimate_clean_action_forward_time(action_t, velocity_t, time_t):
    """Estimate final action for `t=0 noise -> t=1 action` flow convention."""

    return action_t + (1.0 - time_t) * velocity_t


def q_guided_velocity(
    *,
    critic,
    obs_features,
    action_t,
    velocity_t,
    time_t,
    config: QGuidanceConfig,
    proprio=None,
):
    """Return Q-guided velocity for one flow sampling step.

    This implements the forward-time QGF form:

    ```text
    a_hat_1 = a_t + (1 - t) * v_theta(s, a_t, t)
    guided_v = v_theta + beta^-1 * grad_a Q(s, a_hat_1)
    ```

    If the installed SmolVLA sampler uses reversed time or negative `dt`, the
    caller must handle the integration sign at the sampler level.
    """

    import torch

    if config.beta <= 0:
        raise ValueError("QGuidanceConfig.beta must be positive.")

    clean_action = estimate_clean_action_forward_time(action_t, velocity_t, time_t)
    clean_action = clean_action.detach().requires_grad_(True)
    q_value = critic(obs_features=obs_features, action_chunk=clean_action, proprio=proprio)
    grad = torch.autograd.grad(q_value.sum(), clean_action, create_graph=False)[0]

    grad_norm = grad.reshape(grad.shape[0], -1).norm(dim=-1)
    if config.grad_clip_norm is not None:
        max_norm = float(config.grad_clip_norm)
        scale = (max_norm / (grad_norm + 1.0e-6)).clamp(max=1.0)
        view_shape = (grad.shape[0],) + (1,) * (grad.ndim - 1)
        grad = grad * scale.reshape(view_shape)

    guided_velocity = velocity_t + grad / config.beta
    diagnostics = {
        "q_value_mean": q_value.detach().mean(),
        "q_grad_norm_mean": grad_norm.detach().mean(),
    }
    return guided_velocity, diagnostics
