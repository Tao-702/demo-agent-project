# 中文知识库 Agent

这个项目提供一个可以上传资料、提问并查看原文引用的 Web 工作台。

- **对话和工具调用**。本机的 FastAPI 服务通过 OpenAI Python SDK 调用 DeepSeek API（`deepseek-flash`）。模型根据问题选择计算、查询指定时区的当前时间或检索知识库。
- **文档问答**。支持 TXT、Markdown 和带文本层的 PDF。项目在本地用 `BAAI/bge-small-zh-v1.5` 生成 512 维向量，通过 Qdrant 检索相关片段，并在回答中标注原文引用。PDF 引用可以显示页码。
- **Web 工作台**。使用 HTML、CSS 和原生 JavaScript 构建，由 FastAPI 提供页面和 API。页面支持新建会话、恢复聊天历史、上传和管理文档、查看索引状态及打开引用。会话和文档元数据保存在 MySQL。

## 如何复现

准备 Docker、Docker Compose 和 uv。Windows 用户在 Docker Desktop 启用 WSL 集成，然后在 WSL Ubuntu 中进入项目根目录。下面的命令使用 CPU 运行 Embedding，适用于没有 NVIDIA GPU 的评审电脑。

1. 用模板创建本地配置，在 `.env` 中填写自己的 `LLM_API_KEY`、`MYSQL_PASSWORD` 和 `MYSQL_ROOT_PASSWORD`。聊天通过 DeepSeek API 生成，调用会产生 API 用量。

   ```bash
   test -f .env || cp .env.example .env
   ```

2. 下载本地 Embedding 模型并启动服务。

   ```bash
   mkdir -p data/documents data/models
   uv run --locked python -m agent_project.knowledge.download_model
   docker compose -f compose.yaml -f compose.cpu.yaml up -d --build --wait
   ```

3. 打开 [Web 工作台](http://localhost:8002/)。API 接口可在 [Swagger 文档](http://localhost:8002/docs) 查看。

## 验证功能

1. 输入「请计算 `(120 + 80) * 0.35`」，应得到 `70`。
2. 新建 UTF-8 文件 `demo.txt`，写入「月球课程每周一开课，价格为 70 元。」上传并等待索引完成。
3. 提问「根据资料，月球课程多少钱？」并点击答案里的引用，核对原文。刷新页面后可以从历史会话找回这条回答。

自动化测试可在项目根目录运行 `uv run --locked pytest -q`，默认使用模拟聊天模型。
