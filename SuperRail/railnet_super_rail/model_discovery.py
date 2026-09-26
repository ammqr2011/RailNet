from pathlib import Path
import json

SUPPORTED_EXTENSIONS = {".safetensors"}


def discover_model(input_dir: Path) -> dict:
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    config_path = input_dir / "config.json"
    index_candidates = [
        input_dir / "model.safetensors.index.json",
        input_dir / "model.safetensors.index.json",
    ]

    safetensors_files = sorted(
        p
        for p in input_dir.glob("*.safetensors")
        if not p.name.startswith("._") and not p.name.startswith(".")
    )
    index_path = next((p for p in index_candidates if p.exists()), None)

    unsupported = []
    for p in input_dir.iterdir():
        if p.is_file() and p.suffix.lower() in {".bin", ".pt", ".pth", ".gguf"}:
            unsupported.append(str(p.name))

    if not safetensors_files and not index_path:
        raise RuntimeError(
            "SafeTensors dosyası bulunamadı. İlk sürüm yalnızca .safetensors destekler."
        )

    config = {}
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))

    index = None
    if index_path:
        index = json.loads(index_path.read_text(encoding="utf-8"))

    if index and "weight_map" in index:
        shard_names = sorted(set(index["weight_map"].values()))
        shards = [str(input_dir / name) for name in shard_names]
    else:
        shards = [str(p) for p in safetensors_files]

    return {
        "input_dir": str(input_dir.resolve()),
        "config_path": str(config_path) if config_path.exists() else None,
        "index_path": str(index_path) if index_path else None,
        "shards": shards,
        "config": config,
        "unsupported_files": unsupported,
    }
