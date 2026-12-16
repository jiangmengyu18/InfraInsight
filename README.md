# InfraInsight

## 功能

InfraInsight 将模型源码、权重配置和推理实测整理成交互式中文报告。沿一次请求查看各模块的数据流、张量形状、并行通信和缓存行为，比较不同配置下的时延、显存及输出差异。

## 最新动态

- 2026-12-16 新增 [HunyuanImage 3.0 Instruct-Distil](reports/HunyuanImage-3.0-Instruct-Distil.html)，覆盖 DiT 与 VAE、四卡优化和五组 Cache-DiT 对照。
- 已收录 [Vidu S3 Avatar Pro](reports/Vidu-S3-Avatar-Pro.html)，可交互查看不同输入下的序列长度与 KV 缓存需求。

## 使用方式

### 本地阅读

使用有访问权限的 GitHub 账号克隆仓库，使用 Python 3 构建报告。仅需标准库。

```sh
git clone https://github.com/jiangmengyu18/InfraInsight.git
cd InfraInsight
python tools/build.py
```

用浏览器打开 `_site/index.html`。更新时运行 `git pull --ff-only` 并重新构建。构建检查不会发布网站。

### 分析新模型

在支持仓库 Skill 的客户端打开项目，提供模型版本、源码与配置路径、推理场景。可直接使用以下指令。

- `$model-architecture 分析指定模型的文生图路径，核对检查点配置，绘制张量流和并行策略。`
- `$inference-profile 对比基线和优化配置的逐请求记录，统计 P50、P95 和显存变化。`

需要核验昇腾环境时，按 [MindIE Agent 接入说明](docs/mindie.md) 调用本机插件。缺失时先询问是否安装，也可仅做静态分析。将脱敏报告保存到 `reports/`，再运行构建命令更新目录。
