# LLM Archive — ChatGPT/Claude 对话记录索引、搜索与转接工具

> 将导出的 `conversations.json` 转换为一个可浏览、可搜索、可转接给 LLM 的个人对话知识库。

本项目用于整理 ChatGPT / Claude 导出的历史对话。它会先为每条对话生成结构化摘要，再生成向量索引与本地关键词索引，最后提供目录浏览、语义搜索、离线搜索、原文访问和“网页版对话信息包”导出功能。

项目最初由 Claude 编写，当前版本已改为 **OpenAI-only**，并新增了图形化界面、Token/费用估算、离线搜索、Windows/Anaconda 启动脚本和 GitHub 友好的项目结构。

---

## 1. 项目目标

这个工具解决的问题是：

- 导出的 `conversations.json` 很大，不方便人工查找；
- 仅靠文件搜索很难按“领域、用途、深度、关键词、时间线”理解历史对话；
- API 不一定能随时充值，所以需要建库后能离线使用；
- 需要把部分历史上下文打包，方便复制或上传到 ChatGPT 网页版继续对话。

最终效果：

1. 生成一个人类可读的历史对话目录；
2. 生成机器可读的结构化摘要库；
3. 支持本地离线搜索和 OpenAI 语义搜索；
4. 支持打开原始对话文本；
5. 支持生成 Markdown 信息包，用于转接到网页版 ChatGPT 或其他 LLM。

---

## 2. 主要功能

### 2.1 对话解析

支持自动识别：

- ChatGPT 导出的 `conversations.json`
- Claude 导出的 `conversations.json`

解析后会提取：

- 标题
- 日期
- 用户/助手消息
- 当前分支对话内容
- 原始对话文本

新版对 ChatGPT conversation tree 做了改进：优先使用 `current_node` 回溯当前分支；如果缺失，则回退到 DFS 解析，避免只读取第一条 child 导致漏掉实际对话分支。

---

### 2.2 结构化摘要

对每条对话生成结构化摘要，包括：

- `title`：对话标题
- `date`：日期
- `domain`：主要领域
- `purpose`：使用目的
- `depth`：讨论深度
- `keywords`：关键词
- `entities`：重要实体
- `tags`：标签
- `summary`：一句话摘要
- `notable`：特别之处或用户视角

默认摘要模型：

```text
gpt-5.4-nano
```

如果希望摘要质量更高，可在 `config.py` 中改为：

```text
gpt-5.4-mini
```

---

### 2.3 向量索引

使用 OpenAI embedding 为每条摘要生成向量：

```text
text-embedding-3-small
```

输出：

```text
embeddings.npz
```

用于语义搜索和相似对话匹配。

---

### 2.4 多维目录

自动生成：

```text
directory.json
directory.md
```

目录维度包括：

- 按领域 `by_domain`
- 按用途 `by_purpose`
- 按深度 `by_depth`
- 按日期 `by_date`
- 按关键词 `by_keyword`
- 按实体 `by_entity`
- 按标签 `by_tag`
- 按语义聚类 `by_semantic_cluster`

`directory.md` 是给人看的目录纲要；`directory.json` 是给程序、GUI 或后续 RAG 系统读取的机器可读目录。

---

### 2.5 离线搜索

建库后会生成：

```text
lexical_index.joblib
```

它基于本地 TF-IDF / 关键词索引，不需要 API。

默认搜索模式就是离线搜索：

```bash
python 4_search.py "ECG 滤波器实验"
```

也可以显式指定：

```bash
python 4_search.py "ECG 滤波器实验" --mode offline
```

只有使用语义搜索时才会调用 OpenAI API：

```bash
python 4_search.py "ECG 滤波器实验" --mode semantic
```

---

### 2.6 网页版信息包

如果之后不能随时调用 API，可以用离线搜索先找出相关对话，再生成一个 Markdown 信息包：

```bash
python 5_pack.py --query "UAV VB IMM 目标跟踪" --top-k 8
```

或：

```bash
python 4_search.py "UAV VB IMM 目标跟踪" --mode offline --pack
```

输出文件位于：

```text
handoff_packs/
```

信息包包含：

- 当前查询
- 相关历史对话列表
- UUID
- 标题
- 日期
- 领域/用途/深度
- 关键词/实体/标签
- 摘要
- notable
- 原文节选
- 给网页版 ChatGPT 的使用说明

可以直接复制到 ChatGPT 网页版，或作为 Markdown 文件上传。

---

### 2.7 图形化界面

新增 Streamlit 图形化界面：

```bash
streamlit run 5_app.py
```

界面包含：

1. Token/费用预估
2. 建库流程
3. 目录浏览
4. 搜索
5. 网页版信息包生成

建库页面下方有实时日志区，按状态着色显示：

- `[INFO]`
- `[OK]`
- `[WARN]`
- `[ERROR]`
- `$ command`

日志区用于实时展示 `1_parse.py`、`2_embed.py`、`3_cluster.py` 的执行过程。

---

## 3. 文件结构

```text
llm_archive_openai_gui/
├── .streamlit/
│   └── config.toml
├── 0_setup.py               # 环境与 API 检查
├── 1_parse.py               # 解析 conversations.json，生成摘要和原文库
├── 2_embed.py               # 生成 OpenAI embedding
├── 3_cluster.py             # 聚类、目录和离线索引
├── 4_search.py              # 命令行搜索
├── 5_pack.py                # 生成网页版信息包
├── 5_app.py                 # Streamlit 图形化界面
├── archive_core.py          # 共享解析、搜索、工具函数
├── config.py                # 模型、文件名、参数配置
├── estimate_tokens.py       # Token 与费用预估
├── requirements.txt         # Python 依赖
├── run_gui.bat              # Windows GUI 启动脚本
├── run_gui_conda.bat        # Windows + Anaconda 环境启动脚本
└── README.md
```

建库后还会生成：

```text
summaries.json              # 结构化摘要库
conversation_texts.jsonl    # 原始对话文本库
embeddings.npz              # 向量库
directory.json              # 机器可读目录
directory.md                # 人类可读目录
lexical_index.joblib        # 离线搜索索引
token_report.json           # Token 预估报告
token_report.md             # Token 预估报告 Markdown
handoff_packs/              # 网页版信息包目录
```

---

## 4. 安装

建议使用 Python 3.9+。

```bash
pip install -r requirements.txt
```

如果使用 Anaconda：

```bash
conda create -n llm_archive python=3.11
conda activate llm_archive
pip install -r requirements.txt
```

---

## 5. 配置 API Key

在项目根目录新建 `.env` 文件：

```env
OPENAI_API_KEY=sk-xxxx
```

不要把 `.env` 上传到 GitHub。

建议 `.gitignore` 包含：

```gitignore
.env
summaries.json
conversation_texts.jsonl
embeddings.npz
directory.json
directory.md
lexical_index.joblib
token_report.json
token_report.md
handoff_packs/
__pycache__/
*.pyc
```

建议 `.gitignore` 至少包含以下本地脚本规则：

```gitignore
# Personal/local launchers: do not commit real local Anaconda paths
run_gui_conda.bat
run_gui_conda.local.bat
run_gui_local.bat
*.local.bat

# Public templates: safe to commit
!run_gui.bat
!run_gui_conda.example.bat
!run_gui_conda_example.bat
```

推荐仓库中保留：

```text
run_gui.bat
run_gui_conda.example.bat
```

不要提交包含个人本机路径的：

```text
run_gui_conda.bat
run_gui_conda.local.bat
```

如果 `run_gui_conda.bat` 之前已经被 Git 跟踪过，`.gitignore` 不会自动取消跟踪，需要执行：

```bash
git rm --cached run_gui_conda.bat
git add .gitignore README.md
git commit -m "ignore local conda launcher"
```


---

## 6. 快速开始

### 6.1 先估算费用

```bash
python estimate_tokens.py conversations.json
```

输出：

```text
token_report.json
token_report.md
```

这一步不调用 OpenAI API，只做本地估算。

---

### 6.2 建库

按顺序运行：

```bash
python 0_setup.py
python 1_parse.py conversations.json
python 2_embed.py
python 3_cluster.py
```

建库完成后，可以直接搜索：

```bash
python 4_search.py "我之前关于 ECG 实验报告的讨论"
```

---

### 6.3 启动图形化界面

```bash
streamlit run 5_app.py
```

Windows 用户推荐使用：

```bat
run_gui.bat
```

如果使用指定 Anaconda 环境，推荐使用：

```bat
run_gui_conda.bat
```

`run_gui_conda.bat` 会自动：

1. 进入当前项目目录；
2. 激活 Anaconda；
3. 激活 `llm_archive` 环境；
4. 启动 Streamlit GUI。

---

## 7. 典型使用流程

### 第一次使用

```bash
python estimate_tokens.py conversations.json
python 1_parse.py conversations.json
python 2_embed.py
python 3_cluster.py
streamlit run 5_app.py
```

### 以后日常使用

只要以下文件还在：

```text
summaries.json
conversation_texts.jsonl
embeddings.npz
directory.json
directory.md
lexical_index.joblib
```

就不需要重新建库。

重新打开 GUI 后可以直接：

- 浏览目录；
- 离线搜索；
- 打开原文；
- 生成网页版信息包。

这些功能不需要 API。

---

## 8. API 消耗说明

需要 API 的步骤：

| 步骤 | 是否需要 API | 说明 |
|---|---:|---|
| `estimate_tokens.py` | 否 | 只做本地估算 |
| `1_parse.py` | 是 | 调用 OpenAI 生成摘要 |
| `2_embed.py` | 是 | 调用 OpenAI 生成 embedding |
| `3_cluster.py` | 否 | 本地聚类和本地索引 |
| `4_search.py --mode offline` | 否 | 本地离线搜索 |
| `4_search.py --mode semantic` | 是 | 查询语句需要 embedding |
| `5_pack.py` | 否 | 基于本地索引生成信息包 |
| `5_app.py` 目录/离线搜索/信息包 | 否 | 直接读取本地文件 |

---

## 9. 输出文件说明

### `summaries.json`

结构化摘要库。

示例：

```json
{
  "uuid": "xxx",
  "title": "ECG实验报告修改",
  "date": "2026-04-28",
  "domain": "生物医学/生命科学",
  "purpose": "报告/论文写作",
  "depth": "深入/专业",
  "keywords": ["ECG", "滤波器", "LaTeX"],
  "entities": ["AD620", "MATLAB", "Origin"],
  "tags": ["实验报告", "信号处理"],
  "summary": "围绕 ECG 实验报告中的放大器、滤波器和结果讨论进行整理。",
  "notable": "用户关注实验数据如何与理论截止频率和采样率选择联系起来。"
}
```

### `conversation_texts.jsonl`

原始对话文本库，一行一个 JSON。

### `embeddings.npz`

向量索引，包含：

- `uuids`
- `vectors`

### `directory.md`

人类可读目录，适合直接打开浏览。

### `directory.json`

机器可读目录，适合后续开发 GUI、RAG 或数据库系统。

### `lexical_index.joblib`

离线关键词/TF-IDF 检索索引。

### `handoff_packs/*.md`

网页版 ChatGPT 信息包。

---

## 10. Windows 注意事项

### 10.1 终端乱码

Windows 传统 CMD / PowerShell 可能使用 GBK 编码。为避免乱码或 `UnicodeEncodeError`，当前版本的命令行建库日志已尽量改为 ASCII 英文，例如：

```text
[INFO] Input file: conversations.json
[OK] Summaries saved: summaries.json
[NEXT] python 2_embed.py
```

中文内容仍会正常保存在：

```text
summaries.json
directory.md
directory.json
conversation_texts.jsonl
Streamlit GUI
```

如果仍然遇到编码问题，可以在运行前执行：

```bat
chcp 65001
set PYTHONUTF8=1
```

### 10.2 Streamlit 快捷键

Streamlit 默认可能会占用部分浏览器快捷键。当前版本加入了：

```text
.streamlit/config.toml
```

并将 toolbar 设置为 minimal，减少对 `Ctrl+C` 等快捷键的影响。

---

## 11. 模型配置

在 `config.py` 中修改模型：

```python
SUMMARY_MODEL = "gpt-5.4-nano"
SEARCH_SUMMARY_MODEL = "gpt-5.4-nano"
EMBEDDING_MODEL = "text-embedding-3-small"
```

如果想提高摘要质量，可以改为：

```python
SUMMARY_MODEL = "gpt-5.4-mini"
```

如果想进一步节约成本，可以保留默认 `gpt-5.4-nano`。

---

## 12. 从 Claude 版到当前版的更改日志

### v0.2.0 — OpenAI-only 改版

- 移除 Anthropic SDK 依赖；
- `1_parse.py` 从 Claude API 改为 OpenAI Responses API；
- `4_search.py` 搜索结果汇总从 Claude 改为 OpenAI；
- `.env` 只需要 `OPENAI_API_KEY`；
- README 和依赖文件移除 Anthropic 相关说明；
- 默认摘要模型改为 `gpt-5.4-nano`；
- embedding 保留 `text-embedding-3-small`。

### v0.3.0 — 稳定结构化摘要

- 使用 Pydantic / JSON Schema 形式约束摘要输出；
- 增强 JSON 解析失败时的 fallback；
- 保留断点续跑机制；
- 每处理若干条自动保存，降低中途失败损失。

### v0.4.0 — 对话解析增强

- 改进 ChatGPT conversation tree 解析；
- 优先读取 `current_node` 对应的当前分支；
- 增加 DFS fallback；
- 新增 `conversation_texts.jsonl` 原文库；
- 支持通过 UUID 打开原始对话。

### v0.5.0 — 离线能力增强

- 新增 `lexical_index.joblib`；
- 新增 TF-IDF / 关键词离线搜索；
- 默认搜索模式改为 `offline`；
- 只有显式 `--mode semantic` 时才调用 OpenAI API。

### v0.6.0 — 网页版信息包

- 新增 `5_pack.py`；
- 支持按查询生成 Markdown 信息包；
- 支持从搜索命令中直接 `--pack`；
- 信息包可复制到 ChatGPT 网页版继续对话；
- 解决 API 不方便随时充值时的上下文转接问题。

### v0.7.0 — 图形化界面

- 新增 `5_app.py` Streamlit GUI；
- 新增 Token/费用预估页；
- 新增建库流程页；
- 新增目录浏览页；
- 新增搜索页；
- 新增网页版信息包页；
- GUI 支持读取已建好的本地索引，无需每次重建。

### v0.8.0 — Windows / Anaconda 适配

- 修复 Windows GBK 终端下 `UnicodeEncodeError`；
- 命令行建库日志改为 ASCII 英文；
- 新增实时日志区；
- 日志按 INFO/OK/WARN/ERROR 着色；
- 新增 `run_gui.bat`；
- 新增 `run_gui_conda.bat`，用于指定 Anaconda 环境启动；
- 新增 Streamlit minimal toolbar 配置，减少快捷键干扰。

---

## 13. 常见问题

### Q1：建库后关掉 app，再打开还能用吗？

可以。只要以下文件还在，就可以直接使用：

```text
summaries.json
conversation_texts.jsonl
embeddings.npz
directory.json
directory.md
lexical_index.joblib
```

不需要重新调用 API。

---

### Q2：哪些功能不需要 API？

这些功能不需要 API：

- 目录浏览；
- 离线搜索；
- 打开原文；
- 生成网页版信息包；
- 查看 `directory.md`；
- 查看已生成的摘要。

---

### Q3：什么时候还会消耗 API？

以下情况会消耗 API：

- 重新运行 `1_parse.py`；
- 重新运行 `2_embed.py`；
- 使用 `4_search.py --mode semantic`；
- 在 GUI 中选择 API 语义搜索。

---

### Q4：`.sh` 能保证在 Anaconda 环境中运行吗？

不能。Windows 下建议使用 `.bat`，尤其是 `run_gui_conda.bat`。

---

### Q5：为什么命令行日志是英文，文件里仍然是中文？

这是为了兼容 Windows 终端编码。命令行日志使用 ASCII 英文可避免乱码；摘要、目录和 GUI 中的中文内容不受影响。

---

## 14. 免责声明

- 请不要把 `.env`、API Key、私人对话导出文件上传到公开仓库。
- `conversations.json`、`summaries.json`、`conversation_texts.jsonl` 可能包含私人信息。
- 如果要开源，建议只提交代码，不提交个人数据和建库结果。

---

## 15. License

可根据你的实际需要添加许可证，例如 MIT License。
