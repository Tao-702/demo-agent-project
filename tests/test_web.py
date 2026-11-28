from fastapi.testclient import TestClient
from agent_project.main import app


def test_web_assets_and_security_headers():
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert 'lang="zh-CN"' in response.text
        assert 'id="composer"' in response.text
        assert 'id="upload-form"' in response.text
        assert "default-src 'self'" in response.headers["content-security-policy"]
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/style.css").status_code == 200
        assert client.get("/static/%2e%2e/.env").status_code == 404
