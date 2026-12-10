"""Unified training entry point: python -m zero_shot_rl.train <command> [args...]."""

from zero_shot_rl.cli import dispatch

COMMANDS = {
    "exorl": ("zero_shot_rl.train.main_exorl", "Train FB / soft FB on ExORL"),
}

ALIASES = {
    "fb": "exorl",
}

if __name__ == "__main__":
    dispatch("zero_shot_rl.train", COMMANDS, ALIASES)
