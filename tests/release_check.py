"""Run the release suite against disposable services and an opt-in paid model."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
from uuid import uuid4

import httpx


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paid-model", action="store_true")
    args = parser.parse_args()
    name = "agent-release-qdrant-" + uuid4().hex[:12]
    subprocess.run([
        "docker", "run", "--rm", "--detach", "--name", name,
        "--publish", "127.0.0.1::6333", "qdrant/qdrant:v1.20.0",
    ], check=True, stdout=subprocess.DEVNULL)
    try:
        binding = subprocess.check_output(["docker", "port", name, "6333/tcp"], text=True).strip()
        url = "http://" + binding
        deadline = monotonic() + 45
        with httpx.Client(base_url=url, timeout=2, trust_env=False) as client:
            while monotonic() < deadline:
                try:
                    if client.get("/readyz").is_success:
                        break
                except httpx.HTTPError:
                    pass
                sleep(1)
            else:
                raise RuntimeError("Isolated Qdrant did not become ready.")
        command = [
            sys.executable, "-m", "pytest", "-q", "--tb=short", "--run-mysql-integration",
            "--run-qdrant-integration", "--run-embedding-evaluation",
        ]
        if args.paid_model:
            command.append("--run-llm-integration")
        env = {
            **os.environ, "QDRANT_URL": url, "QDRANT_API_KEY": "",
            "AGENT_ACCESS_MODE": "local", "AGENT_ACCESS_KEYS": "",
        }
        return subprocess.run(command, cwd=ROOT, env=env).returncode
    finally:
        subprocess.run(["docker", "stop", name], check=True, stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    sys.exit(main())
