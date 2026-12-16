# InfraInsight

[在线报告](https://jiangmengyu18.github.io/InfraInsight/) · [Vidu S3 Avatar Pro](https://jiangmengyu18.github.io/InfraInsight/reports/Vidu-S3-Avatar-Pro.html) · [MindIE Agent 接入](docs/mindie.md)

围绕具体推理路径做架构分析。固定源码版本，按实际输入推导形状，并用运行数据核对。模型分析在 Agent 所在环境完成，GitHub Actions 只负责构建目录与发布静态页面。

## 在 Codex 中使用

克隆本仓库并在仓库根目录打开 Codex，让客户端发现 [.agents/skills](.agents/skills)。两个 Skill 都能按需使用外部 [MindIE Agent](https://gitcode.com/Ascend/MindIE-Agent)。未安装时可选择安装，或只分析已有文件。仓库不包含插件实现、检查点和原始 trace。

- [$model-architecture](.agents/skills/model-architecture/SKILL.md)　示例「分析 vLLM-Omni 指定提交下的 Wan2.2 图生视频，追踪 VAE、两个去噪模型的切换和四卡通信，生成中文 HTML。」
- [$inference-profile](.agents/skills/inference-profile/SKILL.md)　示例「用我的采集表按 rank、窗口和 step 对齐算子，解释通信和计算是否重叠，并区分冷启动与稳态。」

## 构建与发布

将自包含 HTML 放入 reports，提供 title 和 meta description，公共资源放入 assets。使用 Python 3.11+ 运行以下命令。

```sh
python tools/build.py
python -m http.server 8000 --directory _site
```

浏览 http://localhost:8000/ 检查页面。向 main 推送会触发 Pages 发布。只提交适合公开的数据。

## 方法来源

参考 [blian6/InfraInsight](https://github.com/blian6/InfraInsight) 将模型分析、性能分析和静态发布分开的做法。此处重新编写 Codex 指令、脚本、页面和分析内容。具体结构以报告所指的源码版本为准。
