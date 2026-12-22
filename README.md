# Unified LLM Gateway（Python）

一个面向 Agent Engineering Platform 的统一模型入口。它对上提供 OpenAI Compatible API，对下连接多个 OpenAI-compatible 供应商，并在网关层集中处理模型路由、流式转发、结构化输出、Prompt 模板、用量与成本记录、重试、限流和故障转移。

本项目借鉴了 [CC Switch](https://github.com/farion1231/cc-switch/tree/main/src) 的供应商配置、故障转移、Prompt 管理和用量统计等模块化思路，重新设计为可部署的 Python/FastAPI 服务端。

## 已实现能力

- `POST /v1/chat/completions`：Chat Completions 兼容入口
- `POST /v1/responses`：Responses API 兼容入口
- `GET /v1/models`：返回网关公开的模型别名
- 协议适配器：OpenAI Chat Completions / OpenAI Responses / Anthropic Messages 三套协议统一封装
- 多供应商、模型别名、优先级路由与加权轮询
- 首选供应商失败后自动重试（每路由最多 3 次）和 fallback；带轻量熔断器
- SSE 逐块转发；Anthropic 上游的 SSE 事件会翻译成 OpenAI 风格 chunk
- `response_format.json_schema` / `text.format` 透传及本地 JSON Schema 二次校验
- 非流式结构化输出校验失败后自动把错误反馈给模型修复
- Jinja2 Sandbox Prompt 模板、版本、激活版本和变量渲染
- SQLite 记录 Token、Cost、Latency、TTFT、重试、fallback 和错误
- OpenAI 风格错误对象、Bearer API Key 和按模型独立令牌桶限流
- Docker、健康检查、OpenAPI 文档和自动化测试

## 架构

```text
Client / Agent
      │ OpenAI SDK / HTTP / SSE
      ▼
FastAPI Compatible Layer
      │ 认证 · 按模型限流 · Pydantic 入参校验
      ▼
Prompt Renderer ──► Model Router ──► Retry / Circuit Breaker
                         │
                         ▼
                  Protocol Adapter
       ┌─────────────┬──────────────┬──────────────┐
       ▼             ▼              ▼
 OpenAI Chat   OpenAI Responses  Anthropic Messages
       │             │              │
       └─────────────┴──────────────┘
                     ▼
        Structured Output Validator
                     │
                     ├── JSON / SSE response
                     └── SQLite usage ledger
```

## 快速开始

要求 Python 3.10+，推荐 3.12 和 [uv](https://docs.astral.sh/uv/)。

```bash
cd llm-gateway
cp gateway.example.yaml gateway.yaml
cp .env.example .env
# 编辑 .env 和 gateway.yaml，至少设置一个已启用供应商的 API Key。

uv sync --extra dev
set -a; source .env; set +a
GATEWAY_CONFIG=gateway.yaml uv run uvicorn app.main:app --reload --port 8000
```

打开：

- OpenAPI：<http://localhost:8000/docs>
- 健康检查：<http://localhost:8000/healthz>
- 就绪检查：<http://localhost:8000/readyz>

也可直接运行：

```bash
docker compose up --build
```

## 使用 OpenAI SDK

调用方只知道网关密钥，不需要持有任何上游供应商密钥。

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="replace-with-a-long-random-secret",
)

response = client.chat.completions.create(
    model="smart",  # gateway.yaml 中的公开别名
    messages=[{"role": "user", "content": "解释什么是 Agent Loop"}],
    temperature=0.2,
    max_tokens=800,
)
print(response.choices[0].message.content)
```

### Streaming

```python
stream = client.chat.completions.create(
    model="fast",
    messages=[{"role": "user", "content": "写一个 FastAPI SSE 示例"}],
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

OpenAI 协议族的上游 SSE 原样转发；Anthropic 上游的事件由适配器翻译后再下发。若首个数据块到达前失败，可以安全重试或切换供应商；一旦已有内容发送，网关不会从另一模型续写，以免产生重复或语义错乱，而是发送一个 SSE 错误事件并结束。客户端断开后，网关会关闭上游响应，避免继续消耗 Token。

如业务确实需要在断线后找回已生成的长文本，可在配置中开启 `stream_checkpoint.enabled`。网关会按时间间隔批量保存已解析的文本增量，客户端可用响应头中的 `X-Request-ID` 查询：

```bash
curl http://localhost:8000/v1/streams/req_xxx/checkpoint \
  -H 'Authorization: Bearer replace-with-a-long-random-secret'
```

检查点状态为 `streaming`、`success`、`error` 或 `cancelled`。此能力默认关闭，因为它会持久化模型正文；开启前应先确定加密、权限和数据保留策略。检查点解决网络断线后的内容找回，不会突破模型自身的 Context Window；超长任务仍应由上层 Agent 做分段、摘要或检索式续写。

### Responses API

```bash
curl http://localhost:8000/v1/responses \
  -H 'Authorization: Bearer replace-with-a-long-random-secret' \
  -H 'Content-Type: application/json' \
  -d '{"model":"smart","input":"用三点解释模型路由"}'
```

路由目标声明 `api: responses` 时走 OpenAI Responses 协议适配器；`api: both` 表示上游同时支持 Chat 与 Responses。

### Anthropic Messages 协议

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Authorization: Bearer replace-with-a-long-random-secret' \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-flash","messages":[{"role":"user","content":"你好"}]}'
```

当路由目标声明 `api: anthropic` 时，网关选择 `AnthropicMessagesAdapter`，自动完成：

- 请求体：`system`/`developer` 消息提升为顶层 `system`，`max_tokens` 必填兜底，结构化 Schema 写入 system 提示
- 鉴权：`x-api-key` + `anthropic-version`（需在 provider 配置里填 Anthropic 协议密钥）
- 响应体：`content[].text` 转成 `choices[0].message.content` 或 `output_text`
- 流式：`message_start` / `content_block_delta` / `message_delta` 事件翻译成 OpenAI chunk 或 Responses 事件
- 用量：`input_tokens` / `output_tokens` / `cache_read_input_tokens` 写进统一账本

转换范围限于文本消息：图片、工具调用等 content block 暂不翻译，`tool`/`function` 消息会降级成 user 文本。


## Structured Output

Chat Completions 示例：

```python
response = client.chat.completions.create(
    model="smart",
    messages=[{"role": "user", "content": "提取：Ada，36岁"}],
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "person",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": "integer"},
                },
                "required": ["name", "age"],
                "additionalProperties": False,
            },
        },
    },
)
```

处理链路是：Schema 传给上游模型 → 获取响应 → 本地 `jsonschema` 再校验 → 失败时附带准确校验错误让模型修复 → 达到重试上限后返回 HTTP 422。流式输出会透传原生 Schema，但无法在已经发送内容后进行无损纠错，因此严格业务协议建议使用非流式接口。

## Prompt 模板与版本

新建或发布一个版本：

```bash
curl http://localhost:8000/v1/prompts \
  -H 'Authorization: Bearer replace-with-a-long-random-secret' \
  -H 'Content-Type: application/json' \
  -d '{
    "id":"code-reviewer",
    "name":"代码审查助手",
    "role":"system",
    "content":"你是 {{ language }} 代码审查助手。重点关注 {{ focus }}。",
    "activate":true
  }'
```

在模型请求中引用，无需把完整 Prompt 传给上层应用：

```json
{
  "model": "smart",
  "messages": [{"role": "user", "content": "请审查以下代码……"}],
  "gateway_prompt": {
    "id": "code-reviewer",
    "variables": {"language": "Python", "focus": "并发安全"}
  }
}
```

再次以同一 `id` 调用 `POST /v1/prompts` 会创建新版本。`activate=true` 会将它设为当前版本；请求也可以显式指定 `version`。模板采用 Jinja2 Sandbox 和严格变量检查。

Prompt 模板可以降低重复和配置漂移，但不能从根本上消除 Prompt Injection。生产应用仍应隔离不可信输入、限制工具权限、校验工具参数，并把模型输出当作不可信数据处理。

## 模型路由配置

```yaml
providers:
  vendor_a:
    base_url: https://api.vendor-a.example
    api_key: ${VENDOR_A_API_KEY}
  vendor_b:
    base_url: https://api.vendor-b.example
    api_key: ${VENDOR_B_API_KEY}

models:
  coding:
    strategy: priority
    routes:
      - provider: vendor_a
        model: provider-a-model-id
        api: both
      - provider: vendor_b
        model: provider-b-model-id
        api: chat
```

客户端请求 `coding`，网关把它改写成相应的真实模型 ID。`priority` 按配置顺序尝试；`weighted_round_robin` 用 `weight` 分配首选路由，并保留其他路由作为 fallback。重试只覆盖网络错误、超时和配置中的状态码；普通 4xx 不重试，指数退避为 `base_delay * 2^attempt`（带抖动与上限），默认每个路由最多 3 次。

`api` 字段表示上游协议，决定使用哪个适配器：`chat`、`responses`、`anthropic` 或 `both`（OpenAI 协议族同时支持两个入口）。

限流按模型别名独立计数：

```yaml
rate_limit:
  enabled: true
  requests_per_minute: 60   # 未单独配置的模型使用该默认值
  burst: 10
  per_model:
    coding:
      requests_per_minute: 20
      burst: 5
```

超限返回 `429 rate_limit_exceeded`，并带上令牌桶算出的 `Retry-After`。

当前熔断器和限流器是单进程内存实现。部署多个副本时，应把状态替换为 Redis 等共享存储；接口边界已独立在 `app/services/router.py` 和 `app/core/rate_limit.py`。

## 用量与成本

查询最近调用：

```bash
curl 'http://localhost:8000/admin/usage?limit=20' \
  -H 'Authorization: Bearer replace-with-a-long-random-secret'
```

每条记录包括：

- 请求 ID、时间、入口协议、调用方密钥指纹
- 公开模型、供应商、真实模型
- 输入/输出/缓存 Token 和按配置计算的美元成本
- 总延迟、流式首 Token 延迟（TTFT）
- 重试次数、fallback 次数、状态和错误类型
- 使用的 Prompt ID 与版本

成本取决于 `pricing` 配置，未配置价格时记录为 `0`。流式请求需要上游返回 usage 才能准确记录 Token；调用方应传 `stream_options: {"include_usage": true}`。API Key 只记录不可逆短指纹，不记录原值；Prompt 与用户消息正文也不会写入用量表。

## 错误语义

错误统一为 OpenAI 风格：

```json
{
  "error": {
    "message": "Unknown model alias: demo",
    "type": "invalid_request_error",
    "param": "model",
    "code": "model_not_found"
  }
}
```

- `401`：网关 API Key 无效
- `404`：模型别名或 Prompt 不存在
- `422`：请求校验失败、模板渲染失败或结构化输出不合规
- `429`：网关限流或上游限流且无法 fallback
- `502/503`：上游失败或没有健康路由
- 流开始后的错误：SSE `data: {"error": ...}`，随后 `[DONE]`

## 项目结构

```text
app/
├── api/routes.py          # 兼容 API、Prompt 与管理接口
├── core/                  # 错误、鉴权、按模型限流
├── services/
│   ├── adapters.py        # OpenAI Chat / Responses / Anthropic 协议适配器
│   ├── gateway.py         # 调用编排、流式、重试、结构化纠错
│   ├── upstream.py        # 上游 HTTP 客户端（路径与鉴权来自适配器）
│   ├── router.py          # 路由、加权、fallback、熔断
│   ├── prompts.py         # Prompt 版本和安全渲染
│   ├── structured.py      # JSON 提取与 Schema 校验
│   └── usage.py           # Token、Cost、Latency 账本
├── config.py              # YAML + 环境变量配置
├── schemas.py             # Pydantic 入参/出参模型
└── main.py                # FastAPI 生命周期与组装
```

## 验证

```bash
uv run pytest -q
uv run ruff check .
docker build -t unified-llm-gateway .
```

测试使用内存 Mock Transport 模拟上游，不消耗真实模型额度，覆盖路由回退、重试、结构化纠错、Prompt 注入、SSE、Responses API、Anthropic 协议翻译、按模型限流、鉴权和用量记录。

## 生产化建议

- 密钥放入 Secrets Manager/KMS，不把 `.env` 或 `gateway.yaml` 中的真实密钥提交到仓库。
- 在公网入口增加 TLS、WAF、审计与租户级配额；管理接口最好拆分到内网。
- 多副本部署时将限流、熔断和动态路由状态迁移到 Redis。
- 高吞吐场景将 SQLite 换为 PostgreSQL/ClickHouse，并异步批量写入用量事件。
- 按供应商能力维护路由，尤其是 Responses API、JSON Schema、工具调用和 context window。
- 对敏感数据增加脱敏、区域路由、数据保留期限与供应商 DPA 策略。
