from __future__ import annotations


def load_action_chunk_critic(checkpoint_path, *, device="cpu"):
    import torch

    from guided_action_flow.critics.action_chunk_critic import (
        ActionChunkCritic,
        ActionChunkCriticConfig,
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = ActionChunkCriticConfig(**checkpoint["critic_config"])
    critic = ActionChunkCritic(config)
    critic.load_state_dict(checkpoint["model_state_dict"])
    critic.module.to(device)
    critic.module.eval()
    return critic, checkpoint

