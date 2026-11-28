"""Download the pinned public BGE model into the ignored project data directory."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen
from ..paths import DATA_DIRECTORY

MODEL_ID = "BAAI/bge-small-zh-v1.5"
REVISION = "7999e1d3359715c523056ef9478215996d62a620"
WEIGHTS_SHA256 = "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026"
MODEL_DIRECTORY = DATA_DIRECTORY / "models" / REVISION
FILES = (
    "1_Pooling/config.json", "config.json", "config_sentence_transformers.json",
    "modules.json", "sentence_bert_config.json", "special_tokens_map.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.txt", "model.safetensors",
)


def download(modelscope=False):
    base = f"https://modelscope.cn/models/{MODEL_ID}/resolve/master" if modelscope else f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}"
    for filename in FILES:
        target = MODEL_DIRECTORY / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            continue
        temporary = target.with_suffix(target.suffix + ".part")
        try:
            with urlopen(f"{base}/{filename}", timeout=60) as source, temporary.open("wb") as output:
                while block := source.read(1024 * 1024):
                    output.write(block)
            if filename == "model.safetensors" and hashlib.sha256(temporary.read_bytes()).hexdigest() != WEIGHTS_SHA256:
                raise ValueError("Model weights checksum does not match the publisher.")
            temporary.replace(target)
            print(f"Downloaded {filename}", flush=True)
        finally:
            temporary.unlink(missing_ok=True)
    if hashlib.sha256((MODEL_DIRECTORY / "model.safetensors").read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError("Model weights checksum does not match the publisher.")
    print("Pinned model download verified.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelscope", action="store_true")
    download(parser.parse_args().modelscope)
