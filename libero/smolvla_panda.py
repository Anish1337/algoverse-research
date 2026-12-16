#!/usr/bin/env python3
"""Run one LIBERO Franka Panda task with SmolVLA.

The arm is the LIBERO Franka, and the actions come from the published
lerobot/smolvla_libero checkpoint: 6D end-effector deltas plus a gripper
command. This runs task 0 of the libero_spatial suite for one episode.

hf-libero pins MuJoCo 3.3, which has no Python 3.14 wheel, so this uses
the Python 3.12 environment in libero/.venv. Recreate it with:

    uv venv libero/.venv --python 3.12
    uv pip install --python libero/.venv/bin/python 'lerobot[libero,smolvla]'

Run:

    libero/.venv/bin/python libero/smolvla_panda.py

Anything after the script name is passed through to lerobot-eval.
A longer run of the same task:

    libero/.venv/bin/python libero/smolvla_panda.py --eval.n_episodes=10
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "eval_libero"

# Pinned in the LeRobot simulation docs. Camera names in this checkpoint
# predate the observation.images.image / image2 keys LIBERO exposes now.
REVISION = "a24f1f380461b665158d52acd140152c79e8b36d"
RENAME_MAP = (
    '{"observation.images.image": "observation.images.camera1", '
    '"observation.images.image2": "observation.images.camera2"}'
)


def device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def main() -> None:
    eval_bin = Path(sys.executable).with_name("lerobot-eval")
    if not eval_bin.is_file():
        raise SystemExit(
            "lerobot-eval is not installed for this interpreter.\n"
            "From the repo root:\n"
            "  python3 -m venv libero/.venv\n"
            "  libero/.venv/bin/pip install 'lerobot[libero,smolvla]'\n"
            "  libero/.venv/bin/python libero/smolvla_panda.py"
        )

    os.environ.setdefault("MUJOCO_GL", "egl")
    cmd = [
        str(eval_bin),
        "--policy.path=lerobot/smolvla_libero",
        f"--policy.pretrained_revision={REVISION}",
        f"--policy.device={device()}",
        "--env.type=libero",
        "--env.task=libero_spatial",
        "--env.task_ids=[0]",
        f"--rename_map={RENAME_MAP}",
        "--eval.n_episodes=1",
        "--eval.batch_size=1",
        f"--output_dir={OUTPUT}",
        *sys.argv[1:],
    ]
    print(" ".join(cmd), flush=True)
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
