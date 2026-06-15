from dataclasses import dataclass
from typing import Literal


@dataclass
class DecoderSplattingCUDACfg:
    name: Literal["splatting_cuda"]


DecoderCfg = DecoderSplattingCUDACfg
