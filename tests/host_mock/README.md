# Official benchmark loopback integration

在有 vLLM 0.34.0 benchmark 依赖、FastAPI 和 Uvicorn 的环境中，从项目根目录执行：

```sh
python tests/host_mock/run.py --output /tmp/vllm-native-mock-run
```

输出目录必须尚未创建。脚本创建本地 tokenizer、启动回环 SSE 服务，再从生产 CLI 依次执行联通检查、两档扫描、三轮过载和按请求数的 soak。它核对服务实际收到的请求总数、每轮官方报告和详细 JSON；不连接真实模型。

随后脚本运行 single，发出 2 条预热请求和 3 条正式请求，并核对采样辅助请求的自定义 header 和正式请求计数。 该轮还会检查模型发现次数、JSON 与时间线的文件名，以及 setup.json 记录的实际输入长度。最后以 4 个文档一批运行 random-rerank。
