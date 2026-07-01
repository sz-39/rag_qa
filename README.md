# RAG AI 问答系统

一个基于检索增强生成（RAG）的智能问答系统，支持知识库问答和大模型通用回答。

## 技术栈

- **语言**: Python 3.12
- **Web 框架**: Flask
- **检索**: TF-IDF + 余弦相似度（自定义实现）
- **文本分割**: LangChain RecursiveCharacterTextSplitter
- **LLM**: DeepSeek Chat（兼容 OpenAI API 格式）
- **前端**: 原生 HTML/CSS/JavaScript

## 项目结构

```
rag_qa/
├── web_app.py          # 后端主程序（Flask + RAG 逻辑）
├── template.html       # 前端页面
├── kb.txt              # 知识库文档（可替换）
├── requirements.txt    # Python 依赖
├── .env                # API Key 配置（不提交到 Git）
├── .gitignore
└── 启动.bat            # 一键启动脚本
```

## 快速开始

### 1. 配置环境变量

编辑 `.env` 文件，填入你的 API Key：

```
DEEPSEEK_API_KEY=your_api_key_here
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 启动服务

Windows 双击 `启动.bat`，或在终端运行：

```bash
python web_app.py
```

访问 http://127.0.0.1:5000

## 功能说明

- **知识库问答**：基于 TF-IDF 检索知识库中的相关文本块，结合 LLM 生成回答，并附带参考来源
- **通用问答**：当知识库中无相关信息时，自动使用大模型的通用知识回答
- **参考来源展示**：每次回答会显示引用的知识库片段，方便验证答案准确性

## 运行原理

1. 启动时读取 `kb.txt`，用 LangChain 的文本分割器切分成多个文本块
2. 使用自定义 TF-IDF 引擎构建索引（支持中英文混合检索）
3. 用户提问时，先计算问题与所有文本块的 TF-IDF 相似度，取 Top-5 作为上下文
4. 将上下文和问题输入 LLM，按要求格式生成回答
5. 返回回答内容及对应的参考文本块
