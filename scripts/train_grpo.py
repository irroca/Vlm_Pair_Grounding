"""Launch with accelerate launch --multi_gpu --num_processes 4."""

from vlm_grounding.train.common import cli
from vlm_grounding.train.grpo import train

if __name__ == "__main__":
    cli(train)
