"""Deterministic HTTP provider for isolated container acceptance; never deployed."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
        self.wfile.write(b"ok")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        last = body["messages"][-1]
        message = {"role": "assistant", "content": "你好，这是隔离 Mock 模型。"}
        reason = "stop"
        if last["role"] == "tool":
            result = json.loads(last["content"])
            if isinstance(result.get("result"), list):
                sources = result["result"]
                message["content"] = f"课程价格是 70 元。【{sources[0]['id']}】" if sources else "未找到足够依据。"
            else:
                message["content"] = "计算结果是 " + str(result.get("result"))
        elif "文档" in last["content"] or "计算" in last["content"]:
            name, params = ("search_knowledge", {"query": "月球课程价格"}) if "文档" in last["content"] else (
                "calculator", {"expression": "(120 + 80) * 0.35"})
            reason = "tool_calls"
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "test-call", "type": "function", "function": {
                    "name": name, "arguments": json.dumps(params, ensure_ascii=False),
                },
            }]}
        payload = {"id": "mock", "object": "chat.completion", "created": 0, "model": "container-mock",
                   "choices": [{"index": 0, "finish_reason": reason, "message": message}],
                   "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}}
        status = 200
        if last.get("content") == "upstream-error":
            status, payload = 429, {"error": "private-provider-error-must-not-be-logged"}
        encoded = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 9000), Handler).serve_forever()
