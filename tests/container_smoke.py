"""Opt-in Docker acceptance: isolated volumes, real local embeddings, HTTP Mock LLM.

Run: uv run python tests/container_smoke.py
Requires a previously built agent-project-api:local image and downloaded BGE model.
"""
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
from time import monotonic, sleep
from uuid import uuid4

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]


def safe_diagnostic(output, env):
    values = {**dotenv_values(ROOT / ".env", interpolate=False), **env}
    for name, value in values.items():
        if value and any(part in name.upper() for part in ("KEY", "TOKEN", "PASSWORD")):
            output = output.replace(value, "[REDACTED]")
    return output


def run(args, env, timeout=240):
    result = subprocess.run(args, env=env, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        print(safe_diagnostic(result.stdout + result.stderr, env)[-4000:], flush=True)
        raise RuntimeError(f"Container command failed (exit {result.returncode}); inspect the local test service status.")
    return result.stdout


def wait_ready(client, path="/health"):
    deadline = monotonic() + 180
    while monotonic() < deadline:
        try:
            if client.get(path, timeout=5).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        sleep(1)
    raise RuntimeError("API readiness timed out")


def main():
    env = dict(os.environ)
    project = "agent-container-test-" + uuid4().hex[:10]
    standalone = project + "-standalone"
    base = ["docker", "compose", "-p", project, "-f", "compose.yaml",
            "-f", "tests/compose.container-test.yaml"]
    alice_key, bob_key = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    alice_headers = {"Authorization": f"Bearer {alice_key}"}
    bob_headers = {"Authorization": f"Bearer {bob_key}"}
    with tempfile.TemporaryDirectory(prefix="container-check-", dir=ROOT / "data") as directory:
        env.update(MYSQL_DATABASE="agent_test", MYSQL_USER="agent_test",
                   MYSQL_PASSWORD=secrets.token_hex(24), MYSQL_ROOT_PASSWORD=secrets.token_hex(24),
                   API_PORT="18002", CONTAINER_TEST_DATA=directory,
                   AGENT_ACCESS_KEYS=json.dumps({"alice": alice_key, "bob": bob_key}))
        try:
            # First acceptance stage: image alone, no model credentials or database needed.
            run(["docker", "run", "-d", "--name", standalone, "--read-only", "--cap-drop=ALL",
                 "--security-opt=no-new-privileges", "-p", "127.0.0.1:18004:8000",
                 "agent-project-api:local", "python", "-m", "uvicorn", "agent_project.main:app",
                 "--host", "0.0.0.0", "--port", "8000", "--no-access-log"], env)
            with httpx.Client(base_url="http://127.0.0.1:18004") as client:
                wait_ready(client)
                assert client.get("/health").json() == {"status": "ok"}
                assert client.post("/chat", json={"message": "hello"}).status_code == 503
            run(["docker", "rm", "-f", standalone], env)
            print("PASS standalone image /health and missing-key /chat", flush=True)

            run(base + ["up", "-d", "--no-build", "--wait"], env)
            with httpx.Client(base_url="http://127.0.0.1:18002", timeout=180) as client:
                wait_ready(client, "/ready")
                for path in ("/", "/docs", "/openapi.json", "/static/app.js"):
                    assert client.get(path).status_code == 200
                assert client.get("/sessions").status_code == 401
                client.headers.update(alice_headers)
                identity = run(base + ["exec", "-T", "api", "python", "-c",
                    "import os; from pathlib import Path; assert os.getuid() == 1000; assert not Path('/app/.env').exists(); print('nonroot-clean')"], env)
                assert "nonroot-clean" in identity
                session = client.post("/sessions", json={"title": "container acceptance"}).json()["id"]
                payload = {"session_id": session, "message": "计算 (120+80)*0.35"}
                idempotency = {"Idempotency-Key": str(uuid4())}
                response = client.post("/chat", json=payload, headers=idempotency)
                assert response.status_code == 200 and "70" in response.json()["answer"]
                saved_reply = response.json()
                messages = client.get(f"/sessions/{session}/messages").json()
                assert len(messages) == 2
                assert client.post("/chat", json={"message": "upstream-error"}).status_code == 502
                failure_logs = run(base + ["logs", "--no-color", "api"], env)
                assert "model_http_429" in failure_logs
                assert "private-provider-error-must-not-be-logged" not in failure_logs
                upload = client.post("/documents", files={"file": (
                    "container-test.txt", "月球课程价格是70元，每周一开课。".encode(), "text/plain")})
                assert upload.status_code == 201, "Container embedding/indexing failed"
                document = upload.json()["id"]
                response = client.post("/chat", json={"message": "文档中的月球课程价格是多少？"})
                assert response.status_code == 200
                sources = response.json()["sources"]
                assert sources and sources[0]["document_id"] == document
                assert client.get("/documents", headers=bob_headers).json() == []
                assert client.get(f"/sources/{sources[0]['id']}", headers=bob_headers).status_code == 404
                assert client.get(f"/sessions/{session}/messages", headers=bob_headers).status_code == 404
                print("PASS migrations, HTTP Mock Tool Calling, GPU indexing and citations", flush=True)

                run(base + ["up", "-d", "--no-build", "--force-recreate", "--no-deps", "--wait", "api"], env)
                wait_ready(client, "/ready")
                assert client.post("/chat", json=payload, headers=idempotency).json() == saved_reply
                assert client.get(f"/sessions/{session}/messages").json() == messages
                assert client.get(f"/sources/{sources[0]['id']}").status_code == 200
                response = client.post("/chat", json={"message": "文档中的月球课程价格是多少？"})
                assert response.status_code == 200 and response.json()["sources"][0]["document_id"] == document
                assert client.post(f"/documents/{document}/reindex").status_code == 204
                current_source = client.get(f"/documents/{document}/chunks").json()[0]["id"]
                print("PASS MySQL, Qdrant and original files survive API recreation", flush=True)

                logs = run(base + ["logs", "--no-color", "api"], env)
                for secret in (env["MYSQL_PASSWORD"], env["MYSQL_ROOT_PASSWORD"], "container-test-only",
                               "private-provider-error-must-not-be-logged", "每周一开课", alice_key, bob_key):
                    assert secret not in logs
                for name in ('"event": "llm"', '"event": "http"', '"event": "retrieval"'):
                    assert name in logs
                assert client.delete(f"/documents/{document}").status_code == 204
                assert client.get(f"/sources/{current_source}").status_code == 404
                empty = client.post("/chat", json={"message": "文档中的月球课程价格是多少？"})
                assert empty.status_code == 200 and "未找到" in empty.json()["answer"]
                assert not empty.json().get("sources")
                assert client.delete(f"/sessions/{session}").status_code == 204
                print("PASS structured logs, redaction and cleanup APIs", flush=True)
        except Exception:
            logs = subprocess.run(base + ["logs", "--no-color", "--tail=20", "api"],
                                  env=env, cwd=ROOT, capture_output=True, text=True)
            print(safe_diagnostic(logs.stdout + logs.stderr, env)[-4000:], flush=True)
            raise
        finally:
            subprocess.run(["docker", "rm", "-f", standalone], env=env, capture_output=True)
            run(base + ["down", "-v", "--remove-orphans"], env)
            print("Removed isolated test containers and volumes", flush=True)


if __name__ == "__main__":
    main()
