import io
import json
import subprocess
import sys
from pathlib import Path

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_TEXT_CHARACTERS = 100000
CHUNK_SIZE = 400
OVERLAP = 60
ALLOWED_TYPES = {
    ".txt": {"text/plain"},
    ".md": {"text/markdown", "text/plain"},
    ".pdf": {"application/pdf"},
}


def validate_upload(filename, mime, data):
    if not filename or len(filename) > 200 or any(c in filename for c in ("/", "\\")) or any(ord(c) < 32 for c in filename):
        raise ValueError("文件名无效。")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_TYPES or mime not in ALLOWED_TYPES[suffix]:
        raise ValueError("文件扩展名或 MIME 类型不受支持。")
    if not data or len(data) > MAX_FILE_BYTES:
        raise ValueError("文件必须非空且不超过 5 MiB。")
    if suffix == ".pdf" and not data.startswith(b"%PDF-"):
        raise ValueError("PDF 文件签名无效。")
    return suffix


def extract_local(data, suffix):
    if suffix != ".pdf":
        text = data.decode("utf-8-sig")
        if "\0" in text:
            raise ValueError("文件必须是 UTF-8 文本。")
        pages = [(None, text)]
    else:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted or len(reader.pages) > 100:
            raise ValueError("不支持加密或超过 100 页的 PDF。")
        pages = [(number, page.extract_text() or "") for number, page in enumerate(reader.pages, 1)]
    if sum(len(text) for _, text in pages) > MAX_TEXT_CHARACTERS:
        raise ValueError("抽取文本超过 100000 字符。")
    if not any(text.strip() for _, text in pages):
        raise ValueError("未发现可提取文本；扫描 PDF 需要 OCR。")
    chunks = []
    for page, text in pages:
        for start in range(0, len(text), CHUNK_SIZE - OVERLAP):
            content = text[start:start + CHUNK_SIZE].strip()
            if content:
                chunks.append({"page": page, "position": len(chunks), "content": content})
            if start + CHUNK_SIZE >= len(text):
                break
    return chunks


def extract(data, suffix):
    # Parse untrusted files in a bounded WSL worker, without passing credentials.
    result = subprocess.run(
        [sys.executable, "-m", "agent_project.knowledge.extract", suffix],
        input=data, capture_output=True, timeout=20, env={"PATH": "/usr/bin:/bin"},
    )
    if result.returncode:
        raise ValueError("文本抽取失败。请检查 UTF-8 编码、PDF 文本层、页数及文件内容。")
    return json.loads(result.stdout)


if __name__ == "__main__":
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
    try:
        print(json.dumps(extract_local(sys.stdin.buffer.read(MAX_FILE_BYTES + 1), sys.argv[1])))
    except Exception:
        raise SystemExit(1)
