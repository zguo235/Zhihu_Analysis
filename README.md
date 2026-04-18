# 知乎舆情分析 (Zhihu Sentiment Analysis)

[English Version](README.en.md)

分析任意知乎问题下的公众舆论。只需粘贴问题链接，应用将自动抓取所有回答与评论，执行中文情感分析，生成词云与摘要，并通过交互式仪表盘可视化呈现全部结果。

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt
playwright install

# 设置环境变量
export HF_TOKEN="your_huggingface_token"
export QWEN_TOKEN="your_dashscope_api_key"  # 用于大模型摘要生成

# 启动服务（macOS 用户也可双击 start.command）
python -m uvicorn api.main:app --reload
# 浏览器访问 http://localhost:8000
```

在输入框中粘贴知乎问题链接（例如：`https://www.zhihu.com/question/12345`），点击 **分析** 按钮即可开始。

## 工作原理

1. **数据抓取** — Playwright 携带认证 Cookie 加载知乎页面，通过浏览器 `fetch()` 调用知乎 v4 接口，采集全部回答与评论数据  
2. **情感分析** — XLM-RoBERTa 模型对每条回答/评论进行正向/中性/负向三分类；使用 jieba 进行中文分词与词频统计  
3. **内容摘要** — 支持三种模式：  
   - 默认：通义千问 Qwen 3.6 Plus API  
   - 本地部署：通过 MLX 运行 Qwen3.5-9B（`--llm` 参数）  
   - 无大模型：TF-IDF 抽取式摘要（`--no-llm` 参数）  
4. **可视化呈现** — ECharts 交互式仪表盘，包含关键指标卡、环形图、散点图、词云、观点摘要及可排序的回答表格

## 仪表盘功能

- **关键指标卡** — 回答总数、加权正向率（按点赞加权）、未加权正向率、评论总数  
- **情感分布环形图** — 回答与评论的正/中/负向比例对比  
- **点赞-情感散点图** — 横轴为情感得分，纵轴为点赞数，气泡大小代表评论数量  
- **点赞区间柱状图** — 按点赞区间（0-10 / 10-50 / 50+）统计平均情感得分  
- **中文词云** — 所有回答中出现频率最高的 100 个中文词汇  
- **观点摘要** — 按情感分组（正向/中性/负向）提炼核心观点与关键主题  
- **典型回答卡片** — 展示情感最正向与最负向的回答，并附大模型生成的要点摘要  
- **可交互回答表格** — 支持按点赞数、情感得分、发布时间排序；行展开查看完整内容与详细分析

## 命令行使用

```bash
# 抓取知乎问题数据
python -m scraper.fetch_answers "https://www.zhihu.com/question/<id>"

# 执行分析（默认使用 Qwen API 生成摘要）
python -m analysis.run data/question_<id>.json

# 使用本地 MLX 大模型进行摘要（需 Apple Silicon）
python -m analysis.run data/question_<id>.json --llm

# 不使用大模型，仅用 TF-IDF 抽取式摘要
python -m analysis.run data/question_<id>.json --no-llm

# 小样本测试（仅分析前 N 条回答）
python -m analysis.run data/question_<id>.json -n 3
```

## 环境要求

- Python 3.11 或更高版本  
- 知乎认证 Cookie（保存为 `zhihu_cookies.tsv` 文件）  
- `HF_TOKEN`：用于从 HuggingFace 下载预训练模型  
- `QWEN_TOKEN`：用于调用通义千问 API 生成摘要（可选，不使用大模型时可省略）

## 技术栈

| 组件 | 技术方案 |
|------|----------|
| 数据抓取 | Playwright + 知乎 v4 内部 API |
| 情感分析 | XLM-RoBERTa（twitter-xlm-roberta-base-sentiment-multilingual） |
| 内容摘要 | 通义千问 Qwen 3.6 Plus API / Qwen3.5-9B MLX 本地部署 / TF-IDF 抽取式 |
| 中文分词 | jieba |
| 后端框架 | FastAPI |
| 前端可视化 | ECharts 5 + echarts-wordcloud（单 HTML 文件，无需构建步骤） |

> 💡 **提示**：本项目专为中文舆情分析优化，适用于社会热点、产品反馈、学术讨论等知乎话题的深度情感洞察。如需扩展至其他平台或语言，可基于现有架构灵活调整抓取与分析模块。
