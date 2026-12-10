"""Unified evaluation entry point: python -m zero_shot_rl.eval <command> [args...]."""

from zero_shot_rl.cli import dispatch

COMMANDS = {
    "checkpoint": ("zero_shot_rl.eval.checkpoint", "Evaluate a saved FB / soft FB checkpoint on ExORL tasks"),
    "bls_z": ("zero_shot_rl.eval.bls_z", "Evaluate BLS task latents"),
    "latents": ("zero_shot_rl.eval.latents", "Roll out stored FB latents"),
    "record_episode": ("zero_shot_rl.eval.record_episode", "Record deterministic episode videos"),
    "video": ("zero_shot_rl.eval.video", "Render rollout videos of stored latents"),
}

ALIASES = {
    "bls": "bls_z",
}

if __name__ == "__main__":
    dispatch("zero_shot_rl.eval", COMMANDS, ALIASES)
