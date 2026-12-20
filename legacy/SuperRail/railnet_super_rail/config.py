from dataclasses import dataclass
from pathlib import Path


@dataclass
class EncoderConfig:
    input_dir: Path
    output_dir: Path
    block_elements: int = 65536
    verify_each_tensor: bool = True
    compression_level: int = 6
