"""Unified finetuning entry point: python -m zero_shot_rl.finetune <command> [args...]."""

from zero_shot_rl.cli import dispatch

COMMANDS = {
    "online_inference": ("zero_shot_rl.finetune.online_inference", "OpTI-BFM online task-vector adaptation"),
    "anfis_z": ("zero_shot_rl.finetune.anfis_z", "Latent adaptation (LoLA / ReLA / CEM / CMA-ES / OpTI-BFM) with ANFIS or direct z"),
}

ALIASES = {
    "opti": "online_inference",
    "anfis": "anfis_z",
}

if __name__ == "__main__":
    dispatch("zero_shot_rl.finetune", COMMANDS, ALIASES)
