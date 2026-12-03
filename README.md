# vllm-suite

在同一个容器里用 OpenCompass 测远程模型精度，用 vLLM 0.34.0 官方客户端测服务性能。

## 在已启动的容器内运行

标准镜像和 fat 镜像都带有中文默认配置示例。第一次使用时，在容器内执行：

```bash
cd /workspace
cp -n example/.vllm.conf .vllm.conf
```

编辑 `.vllm.conf`，填写服务地址、服务端模型 ID，以及与服务匹配的本地 tokenizer 路径。示例默认启用四阶段压测和 CEval 精度评测，文件内还提供 ShareGPT 和 coding 的并发扫描配置、仅开放聊天接口时的 coding 配置，以及官方压测参数的默认值与用途。[查看默认配置示例](workspace/example/.vllm.conf)

**当前目录已有填好的 `.vllm.conf` 时，直接在容器终端执行：**

```bash
vllm-suite
```

配置挂载在其他位置时，传入容器内路径，例如 `vllm-suite --config /config/.vllm.conf`。第一次使用时，在容器内可写的工作目录执行 `vi .vllm.conf`，按下面三个例子选一个填写。把 `target-server:8000`、模型名和 tokenizer 路径换成实际值。

### 只跑精度

下面的配置运行 CEval，从只读挂载的 `/nas/ceval-exam` 读取数据。只跑精度可省略 tokenizer。

```yaml
model:
  name: target-model
  base_url: http://target-server:8000/v1
execution:
  accuracy:
    datasets: [ceval]
```

保存后执行 `vllm-suite`。需要裁判的科目（HalluQA、FollowBench、FinSafetyBench）在 `execution.accuracy.judge` 中配置裁判模型。[十一项精度评测与数据准备](docs/full-accuracy-evaluation.md)

**使用 OpenCompass 官方模型类。** 在目标 `model` 或 `execution.accuracy.judge` 下分别配置 `opencompass`。例如目标模型走 Chat Completions 流式接口：

```yaml
model:
  name: your-model
  base_url: http://target-server:8000/v1
  api_key: "your-key"
  tokenizer: /opt/tokenizers/qwen3.8-flash-next  # 选择与服务端匹配的本地 tokenizer
  opencompass:
    type: OpenAISDKStreaming
    stream: true
    retry: 2
    openai_extra_kwargs:
      top_p: 0.9
  opencompass_generate:
    max_out_len: 2048
execution:
  accuracy:
    datasets: [ceval]
```

`type` 支持固定版本 `opencompass.models` 导出的远程模型类名，也支持该包内的完整类路径。其余字段按原名传给官方构造函数，`opencompass_generate` 中的字段传给官方 `generate()`。可填写该类接受的 YAML 可表示参数；构造器签名在预检阶段校验。`status_code_mappings` 的 HTTP 状态码在 YAML 中写为带引号的键，例如 `{"429": "rate limited"}`，接入层将其还原成官方类使用的整数键。省略 `opencompass` 时沿用原有精度客户端。压测继续由 vLLM 负责。

角色提供模型名、服务地址和 tokenizer。要求完整 `url` 的类在 `opencompass.url` 填写请求地址。`OpenAISDK` 和 `OpenAISDKStreaming` 可继承显式角色密钥和请求头。继承时所有服务地址须同源，HTTP 客户端禁用环境代理，并拒绝显式代理、跟随重定向和未经验证的传输设置。原生 key 覆盖角色 key，同名原生头覆盖对应共享头，其余共享头继续生效。其他类使用各自的原生认证参数。角色显式设置的 `max_tokens` 提供 `max_out_len`。常规生成省略该字段时使用官方默认值。精度进程与原生裁判子进程在转发标准输出及标准错误前遮盖已知配置密钥和请求头值。配置快照只公开已知的数值和开关参数，重跑前需恢复脱敏字段。

精度参数通过 JSON 传给工作进程。YAML 中的日期字符串请加引号（例如 `"2026-11-30"`）；不兼容的值会在发起压测前报出字段位置。目标和裁判的相对 tokenizer 路径以启动套件时的工作目录为基准，HalluQA 裁判子进程沿用这个目录。本地 tokenizer 目录都是输入，输出目录应与它们分开。以 `./` 或 `../` 开头的路径即使尚未创建，也会在创建运行目录前检查重叠。官方 verbose 日志中的请求头值在输出时脱敏，包括 Python 字典和 JSON 打印产生的转义形式。

例如 `model.api_key_env: PERF_KEY` 配合 `model.opencompass.key: ENV` 时，perf 读取 `PERF_KEY`，OpenAI 精度类读取 `OPENAI_API_KEY`。后者缺失或为空时，精度预检报错；串行运行会在启动 perf 前发现此错误。使用原生认证并配置 `opencompass.openai_proxy_url: ENV` 时，精度预检也会检查 `OPENAI_PROXY_URL` 是否已设置。共享 `headers.Authorization` 会作为 SDK 请求头发送，覆盖 SDK 自动生成的 Bearer 头。共享头与原生头同名时，`openai_extra_kwargs.extra_headers` 优先，其次是 `http_client_cfg.headers`，名称按大小写不敏感匹配。只跑 accuracy 时，已覆盖的共享头无需设置对应环境变量。只跑 perf 时不会解析 OpenCompass 类。

对 `OpenAISDK` 和 `OpenAISDKStreaming`，精度 `setup.json` 中的 `target.model` 和 `judge.model` 保留角色配置名，同一角色的 `effective_model` 记录最终请求体中的模型标识。HalluQA 的 `score/run.json` 同样记录裁判的 `effective_model`。共享模型名和请求模型标识按相同规则归档。请求头值包括 OpenAISDKResponse 的 `response_kwargs.extra_headers` 和 `openai_extra_kwargs.extra_headers` 中配置的值。只要模型名包含该角色的已知密钥或请求头值，统一配置快照和精度报告就把该标识写为 `[REDACTED]`，重跑时需填回原值。精度 CLI 收到中断信号后，进度条和收尾诊断暂存，先将运行状态和可恢复的子集成绩写盘，再给 stdout 和 stderr 合计最多 1 秒转发剩余日志。每个数据集的最终提交只选一个成绩来源。正常完成使用返回的行集，`IncompleteSubsets` 使用异常携带的行集（空列表也有效）。执行中发生其他异常或中断时，只读当前数据集最近一次原子写入的 `metrics.partial.json`。单独写完子集报告尚未更新检查点时，该子集不参与中断恢复。汇总一次性发布成绩、错误和数据集状态；已发布的其他数据集保持原成绩。可解析的 `metrics.partial.json` 按行恢复有效分数；评分生成、检查点恢复和汇总写入共用指标行校验。带计分样本数的行要求 `0 < scored <= expected`，覆盖率须与 `scored / expected` 一致。子集完成状态按已评估样本数判断，各指标保留自己的计分单位和分母。旧版 5、6 列成绩行可直接恢复。格式错误、分数非数值或越界、含非有限数值的行会跳过，原因和行号（从 1 开始）记入 `summary.json.errors`。整个文件无法解析时记录文件级错误。评测结束后在排空日志期间收到 SIGINT 或 SIGTERM，同样从收到信号起最多等待 1 秒，分别以 130 或 143 退出，保留已经写盘的评测结果。下游停止读取时，末尾日志可能被丢弃。

流式类可用 `opencompass_generate.temperature` 设置生成温度。如果同时填写原生构造参数 `opencompass.temperature`，由官方类决定优先级。**非流式 `OpenAISDK` 请在构造参数里设温度**，例如 `opencompass: {type: OpenAISDK, temperature: 0.8}`。固定版本的非流式类从构造参数读取请求温度，单独设置 `opencompass_generate.temperature` 会在常规请求中发送 `null`。

非流式 Chat Completions 选择 `OpenAISDK`。固定版本的 `OpenAISDKStreaming(stream=False)` 回退调用存在参数数量错误。HalluQA 原生裁判支持上述两个 SDK 类，每题顺序生成五票，题间并发由 `judge_concurrency` 控制。协议默认长度为 10、温度为 0、top_p 为 0.5。裁判同时设置 `extra_body` 和 `openai_extra_kwargs.extra_body` 时，后者替换前者；接入层按最终请求判断 temperature 和 top_p，缺少 top_p 时补 0.5。两个参数容器均可省略或填 `null`；显式的 `top_p: null` 会原样发送。显式 `judge.max_tokens` 可覆盖长度，`judge.opencompass_generate.max_out_len` 优先。裁判协议不兼容时按 HalluQA 阶段错误处理。精度运行的 `setup.json` 和 HalluQA 裁判的 `score/run.json` 都用 `effective_sampling` 记录合并后的采样字段（如 temperature 和 top_p），并单独保留脱敏的构造和生成参数。LongBench 在 `setup.json` 的 `protocols.longbench` 中记录目标模型类及其构造器公开的裁剪模式和序列长度上限。


### 只跑压测

```yaml
model:
  name: target-model
  base_url: http://target-server:8000/v1
  tokenizer: /nas/modelscope/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master
execution:
  perf:
    stage: connectivity
```

保存后执行 `vllm-suite`。此例只做联通探测，每个长度档发送一个请求。将 `stage` 改为 `all` 即运行联通、扫描、过载和长稳四个阶段。tokenizer 填容器中能直接读取模型 tokenizer 文件的目录。[压测配置与报告](docs/performance-testing.md)

### 先跑压测，再跑精度

```yaml
model:
  name: target-model
  base_url: http://target-server:8000/v1
  tokenizer: /nas/modelscope/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master
execution:
  perf: {}
  accuracy: {}
```

保存后执行 `vllm-suite`。这会先跑默认四阶段压测，成功后再跑 CEval。启动前须同时准备 tokenizer 和所选精度数据。目标服务需要鉴权时，在 `model` 下填写 `api_key: "实际密钥"`，也可以用 `api_key_env` 引用环境变量。示例地址必须从容器可达，容器内的 `localhost` 指容器自身。

### 查看本次运行

终端的 `Run directory:` 会打印实际路径，默认是 `/tmp/vllm-suite/<UUID>/`。统一入口先用压测环境的 vLLM 解析每档完整参数，校验输入与输出目录互不重叠，再创建运行目录。原生长选项名称支持连字符和下划线两种写法。根目录的 `summary.json` 记录整体和阶段状态，`effective-config.yaml` 保存脱敏配置，`perf/` 和 `accuracy/` 分别保存对应结果。启用精度时，`dataset-map.json` 记录本次解析的数据集路径。要写入已挂载的本地结果盘，可在启动时执行 `vllm-suite --output /outputs`。

### 已有 JSON 配置

下面每行都是容器内的独立命令，按任务选一行。示例假定配置已挂载到 `/config`，配置里引用的路径也在容器内可读。

| 任务 | 容器内命令 |
|---|---|
| 只跑精度 | `eval-suite --config /config/suite.local.json --output /outputs` |
| 只跑四阶段压测 | `perf-suite --config /config/perf.json --output /outputs --stage all` |
| 单次官方压测 | `perf-suite --config /config/perf.native.json --output /outputs` |
| 先压测再精度 | `perf-then-eval /config/perf.json /config/suite.local.json` |

独立入口在输出根目录下创建并打印时间戳子目录。串行入口 `perf-then-eval` 默认读取表中的两份 JSON，使用默认路径时可只输入 `perf-then-eval`。每次运行创建 `/tmp/vllm-suite/<UUID>/`，其中 `perf/` 和 `accuracy/` 共用本次 UUID。可用 `--output /outputs` 指定结果根目录。

### 完整 YAML 与压测参数

纯文本 random 压测可在 `execution.perf` 下设置 `sample_workers: 8`，single 和各分阶段均生效。默认值为 1，使用原生采样。设置大于 1 时，每轮共用原生 seed 和前缀，并行生成 prompt；需要随机补 token 的样本由主进程按原顺序生成；其他数据集和单样本轮次仍走原生路径。中断压测或任一采样进程失败时，套件终止并回收本轮采样进程。独立 single 入口自动发现模型时，采样进程使用服务返回的模型根路径加载 tokenizer。每个采样进程加载 tokenizer，按客户端可用 CPU 和内存设置数量。请求并发由 single 的 `--max-concurrency` 或 scan 的 `concurrency` 控制。

调用 `vllm bench serve` 时，终端实时显示原生启动信息、请求进度条和结果表。进度条写入 stderr，启动信息和结果表写入 stdout。每轮结果表同时保存在运行目录的 `vllm-report.txt`。终端输出或进度条的管道断开后，测量和结果归档继续运行。

精度评测默认向 stderr 显示各数据集、子集的目标模型生成进度（`target`）。需要裁判模型的科目还会显示评分进度（`judge`）。计数单位是样本，同一条样本的重试或多票评分只计一次。

从 vLLM 0.11 升级已有配置时，将 `--custom-skip-chat-template` 改为 `--skip-chat-template`。0.34 已移除 `sonnet` 数据集及其专用长度参数。

IPv6 连接可写 `--host ::1 --port 8000` 或 `--host '[::1]' --port 8000`。填写完整 URL 时，地址需加方括号，例如 `--base-url 'http://[::1]:8000'`。

random、random-mm、random-rerank 和 prefix_repetition 由客户端生成样本，须省略 `--dataset-path`。使用 `random-rerank` 并开启 `--no-reranker` 时，`--num-prompts` 和 `--random-batch-size` 都至少为 2。
timed_trace 使用 `openai` 或 `vllm` completions 后端。
openai-embeddings-chat、openai-embeddings-clip 和 openai-embeddings-vlm2vec 每次接收一段对话；使用 random 时 batch size 设为 1。
random 配合 vllm-rerank 时，每批首条为 query，其余为文档，尾批也须至少两条。
timed_trace 以及使用 OpenAI 兼容生成后端的 random、random-mm 会自动开启 `ignore_eos`，各轮 `setup.json` 记录生效的选项值。

`perf.stage` 支持 `all`、`connectivity`、`scan`、`overload`、`soak`、`single`。使用 random 数据集并省略 `profiles` 时，四阶段默认使用 4k、16k、64k 三个输入档，每档输出预算均为 1536 tokens。分阶段运行 ShareGPT、InstructCoder 等其他数据集时，须显式配置 `execution.perf.profiles`。scan 每档请求数为并发度的 10 倍，overload 默认在 192、256 各打三轮独立脉冲，soak 按 scan 的选档发 1000 个请求。官方参数按字符串数组写在 `perf.bench`，每个 profile 的 `bench` 追加在后。默认参数、公共 `bench` 和 profile 的 `bench` 按顺序传给官方解析器。省略 `profiles` 时，公共 `bench: [--random-output-len, "128"]` 将三个默认输入档的输出预算统一为 128 tokens。分阶段运行要改输入长度，须显式配置 `profiles` 并按实际输入长度命名，各档可单独覆盖公共输出预算。单次压测可用 `bench: [--seed, "7"]` 设置 seed；分阶段 random 数据集每轮使用传入参数和时间戳的哈希生成不同的 seed，覆盖配置值，实际值记录在各轮 `setup.json` 的 `options.seed` 中，新运行的离线重建会校验该配置与测量记录的绑定。其他数据集仍使用配置值。`model.base_url` 和 `--base-url` 可包含服务路径前缀，禁止带用户名、密码、查询串或片段。seed 取值范围为 0 到 4294967295（含两端）。压测会统一协议名大小写、去掉服务根地址末尾的斜杠，再拼接模型与 profiler 路径。显式配置的 `--endpoint` 必须是以单个 `/` 开头的路径；vLLM 0.34.0 压测不支持查询串或片段，预检会报错。首次发流和后续重定向均校验最终生效的服务地址。默认聊天请求地址为 `model.base_url` 追加 `/chat/completions`。默认保存官方汇总报告；在 `bench` 加 `--save-detailed` 可保留逐请求明细。每个 profile 的公共参数与专用参数合并后确定连接地址：显式 `--host` 或 `--port` 启用官方 host/port 模式，和显式 `--base-url` 同时出现会在发流前报错。SLO 支持单独覆盖任一阈值。选档时保存 SLO 和吞吐比例；重建发现规则变更时保留历史并发值，标记证据无法确认，总报告为失败。重建时，已提交测量的请求计数状态出现冲突，会使总报告失败，并保留原始计数与历史选档值。生成请求使用 openai 或 vllm 后端时，路径以 /completions 结尾；/chat/completions 使用 openai-chat 后端。单次运行 custom、custom_audio、custom_image、spec_bench 和 speed_bench 时，`--num-prompts 0` 或负数表示选取全量记录。单次 timed_trace 使用 `--no-self-timed`（独立 JSON 可写 `"self_timed": false`）关闭轨迹定时。单次压测的 --request-rate 接受正有限数或 inf（不限速），有限请求速率下可设 `--burstiness inf` 按固定间隔发流。单次压测显式填写 `--max-concurrency` 时必须为正整数，省略表示客户端不限制在途请求数。分阶段仅支持生成请求，最终路径以 `/v1/embeddings` 结尾时请使用 `single`。仅生成请求支持 `--goodput`，延迟阈值须为有限非负数（毫秒）。`--random-batch-size` 默认为 1，单次 random embeddings、random 配合 vllm-pooling 或 vllm-rerank和 random-rerank 可设置大于 1 的批大小。Responses 后端的路径以 `/responses` 结尾。分阶段运行需要 tokenizer 计算 TTFT、TPOT。启用时间线时，`--timeline-itl-thresholds` 填两个逗号分隔的毫秒数，如 `25,50`。单次和分阶段均可单独导出 `--plot-timeline` 或 `--plot-dataset-stats` 图表。每轮的 `summary.json` 在 `export_files` 中记录实际导出文件的相对路径、大小和 SHA-256。百分位取值范围为 0 到 100（含两端）。官方默认百分位指标为 ttft,tpot,itl。embeddings 默认输出 e2el。单次升压需同时设置策略、起始和结束 RPS，满足 0 < 起始 RPS ≤ 结束 RPS；--request-rate 保持默认 inf。阶段编排管理并发、请求数及发起速率；要自行指定这些参数，请选择 `single`。

分阶段修改输入长度（包括 --input-len）须显式配置 profiles。通用长度和对应数据集长度填写不同值时，阶段预检会指出冲突档位。--num-warmups 和 --probe-request-rate 在分阶段仅接受 0。引用外部音频文件的 custom_audio 使用 single。

使用本地 `custom_audio` JSONL 时，保留默认的 tokenizer 初始化。音频聊天使用 `--backend openai-chat --endpoint /v1/chat/completions --enable-multimodal-chat`，请求的 `messages` 会包含 `input_audio`。若加上 `--skip-tokenizer-init`，vLLM 0.34.0 会跳过音频读取，纯文本请求也可能计为成功，此时延迟和吞吐只反映文本负载。音频转写使用 `--backend openai-audio --endpoint /v1/audio/transcriptions`，保持默认关闭的多模态聊天选项，以文件形式上传音频。

单次压测默认跳过就绪探测，可用 `--ready-check-timeout-sec` 指定正数秒数启用。原生重试期限无法中断已经发出的 HTTP 请求。vLLM 0.34.0 的 embeddings 请求体优先使用 --served-model-name，省略时使用 --model。单次转写可使用 `openai-audio` 搭配 HF ASR 或本地 `custom_audio` JSONL，纯文本 random 与音频接口的组合在预检时报错。客户端采样后会检查媒体内容，含图片或视频的 ShareGPT 样本需使用聊天接口；纯文本样本可用于 embeddings。报告中的 `dispatched` 统计通过同源校验、开始 HTTP 发送尝试的正式请求，重定向只计一次，本地组包失败计为 0。

使用 vLLM 0.34.0 压测图片时，`custom_image` 的 `prompt + image_files` 格式默认将图片单独存放。原生 `openai-responses` 后端只将 `prompt` 写入请求的 `input`，这种组合即使请求成功，时延和吞吐也只反映文本负载。要测这种格式的图文请求，请使用 `openai-chat` 和 `/v1/chat/completions`。

vLLM 0.34.0 原生后端负责发流、SSE 解析、成功判定和计时。生成请求沿用数据集提供的请求 ID；random 使用 --request-id-prefix 加样本序号，各轮可重复。就绪探测没有自动生成的 ID。`--random-range-ratio` 可用 `{"input":"0.25","output":"0"}` 分别设置输入和输出的长度变化比例。random 的 `--random-range-ratio` 须满足 `0 ≤ ratio < 1`，所有档位在首次发流前校验。

完整模板含全部阶段、十一项精度配置和 vLLM 0.34.0 的官方参数示例。容器内可从 `/opt/evaluation/docs/examples/vllm.full.conf` 复制。[查看全参数 YAML](docs/examples/vllm.full.conf)

压测和精度共用目标模型请求头和密钥。可直接填写 `model.api_key` 和 `model.headers`，例如 `headers: {X-Route: "canary"}`。裁判在 `execution.accuracy.judge` 使用相同字段。运行配置快照对这些值脱敏，原始配置文件含明文。也可用 `headers_env` 引用环境变量。例如 `headers_env: {X-Tenant-ID: TARGET_TENANT_ID}` 会将容器内 `TARGET_TENANT_ID` 的值作为 `X-Tenant-ID` 发送。用 `docker run -e TARGET_TENANT_ID ...` 传入宿主机已导出的变量。独立 `eval-suite` 的 JSON 配置对应 `target.headers_env` 和 `judge.headers_env`。压测可用 `execution.perf.bench: [--header, "X-Route=load"]` 覆盖单个请求头。分阶段压测的 `profiles[].bench` 优先级最高。同名头忽略大小写，其他头继续继承。独立 JSON 的顶层和 profile 的 `vllm_bench_serve.header` 也按此规则合并。压测会在首次发流前校验每个档位合并后的请求头。

`--header` 使用 `NAME=VALUE`，名称和值两端的空格、制表符会被移除，值中可包含等号。发送时使用的头值也用于对错误信息脱敏。单次 embeddings 压测以及 `--profile` 的启动、停止请求也会携带这些头；旧精度客户端的目标模型和裁判只跟随同源重定向（协议、主机、端口都相同）。HalluQA 裁判拒绝跨域重定向；开启 `continue_on_error` 后记录该题失败并继续后续题。启用 --profile 时，vLLM 原生 benchmark 在正式测量前后调用控制端点。控制端点返回 HTTP 403 时，原生聊天后端可继续测量；traffic_status 只反映正式请求。终端或重定向日志写入失败时，任务继续向运行目录归档。

## 打包内置数据集的镜像

`vllm-suite:datasets` 包含十一项精度评测数据（FollowBench 含中英文），以及压测示例使用的 ShareGPT 和 InstructCoder、三套指定模型 tokenizer。random 压测在运行时生成输入。构建前按[精度数据准备](docs/full-accuracy-evaluation.md)和[压测数据准备](docs/performance-testing.md#压测数据准备)整理两个本地目录。精度目录下应直接看到 `ceval-exam/` 等九项数据，压测目录下应有 `sharegpt/sharegpt.json` 和 `instructcoder/train.json`。HalluQA 和 FollowBench 由基础镜像提供。fat 构建从只读输入按固定官方清单打包并校验 CEval 的 156 个 CSV，并通过精度入口分别校验 FollowBench 中英文的六类数据。

在项目根目录执行，路径换成实际宿主机目录。先从已有模型目录准备 tokenizer 构建上下文。脚本校验三个官方版本的 tokenizer、配置和模板 SHA-256，准备成功后才发布目录；镜像构建会再次校验转换后的全部文件；准备脚本从只读 GLM 配置生成兼容当前客户端的新文件，源快照只需读权限。当前固定版本分别为 DeepSeek `08c8657f02291e11b6f6b63e0e16014f8e748518`、Qwen `812d96e10a0dd82b69d749e68693698cf6c36daa`、GLM `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`。

```bash
python3 scripts/prepare_fat_tokenizers.py \
  --deepseek /实际目录/DeepSeek-V4.1-Flash-1017 \
  --qwen /实际目录/Qwen3.8-Flash-Next \
  --glm /实际目录/GLM-5.3-Flash \
  --output /tmp/vllm-suite-tokenizers
```

使用支持命名构建上下文、能读取本地镜像的 Docker BuildKit 构建器。每次发布都从当前源码构建 `suite-core`，再以该 core 生成 fat 镜像。精度数据、tokenizer、ShareGPT 和 InstructCoder 在独立阶段离线校验，最终镜像只继承 core 的层并复制四组校验后的资源。

```bash
docker build --platform linux/amd64 --target suite-core -t vllm-suite:core .
docker build --platform linux/amd64 -f Dockerfile.datasets --build-arg SUITE_IMAGE=vllm-suite:core \
  --build-context accuracy-data=/mnt/nas/vllm-suite/datasets \
  --build-context perf-data=/mnt/team-data/perf-data \
  --build-context tokenizer-data=/tmp/vllm-suite-tokenizers \
  -t vllm-suite:datasets .
docker image inspect --format '{{len .RootFS.Layers}} layers' vllm-suite:core vllm-suite:datasets
docker save -o vllm-suite-datasets.tar vllm-suite:datasets
```

日常改 Python 可以先用已有 amd64 镜像运行针对性测试。在宿主机项目根目录执行，例如检查分阶段压测和报告重建：

```bash
docker run --rm --platform linux/amd64 --network none -v "$PWD:/src:ro" -w /src \
  --entrypoint /opt/perf-venv/bin/python vllm-suite:datasets \
  -m unittest discover -s tests -p test_perf_native_stages.py
```

发布前再跑全套测试、构建并导出 tar。复用同一 BuildKit 构建器时，只改 README 或 docs 会命中文档之前的校验缓存；仅替换 InstructCoder 数据会重跑其抽样，前面的精度、tokenizer 和 ShareGPT 校验可复用。业务脚本与示例配置放在依赖安装层之后，修改它们可复用 OpenCompass、Torch 和 vLLM 环境。修改运行代码或依赖时，重新执行上面的 core 和 fat 两条构建命令，让校验使用新版运行环境。

构建时会将数据放到默认映射指定的位置，并用镜像自带的映射校验十一项精度数据。构建还会断网调用 vLLM 官方适配器，逐条检查内置 ShareGPT 的媒体引用（即使不配置快照也必须能运行），再从 ShareGPT 和 InstructCoder 各抽取 1 个请求样本；无法抽样时构建失败。运行 `vllm-suite` 时只需在 `execution.accuracy.datasets` 选科目，可省略 `dataset_map`。独立入口 `eval-suite` 的 JSON 配置也可省略该字段，自动读取镜像设置的 `DATASET_MAP`。显式填写的映射路径优先。

在目标机器上导入后，从含有 `.vllm.conf` 的目录启动。下面的命令可直接运行精度评测。数据位于镜像内部的默认路径，挂载整个 `/nas` 会遮住它们。运行压测时，将 `model.tokenizer` 设置为 `/opt/tokenizers/deepseek-v4.1-flash-1017`、`/opt/tokenizers/qwen3.8-flash-next` 或 `/opt/tokenizers/glm-5.3-flash`。fat 镜像将内置 tokenizer 设为所有运行用户可读，并以非 root 身份验证离线加载。DeepSeek 附带的兼容模板仅支持 InstructCoder 使用的单条文本 user 消息和生成提示，使用官方 chat 模式；其他消息格式会报错。GLM 配置为适配现有 Transformers 做了转换，两者均需用实际服务核对 token 计数。其他模型可另行只读挂载 tokenizer。模型服务地址和密钥仍按原配置提供。

```bash
docker load -i vllm-suite-datasets.tar
mkdir -p outputs
docker run --rm -v "$PWD/.vllm.conf:/workspace/.vllm.conf:ro" \
  -v "$PWD/outputs:/outputs" -e TARGET_API_KEY -e JUDGE_API_KEY \
  vllm-suite:datasets vllm-suite --output /outputs
```

## 准备 NAS 数据

从下载全部数据到启动容器和查看结果，请参阅[全量精度评测操作指南](docs/full-accuracy-evaluation.md)。

在容器内执行 `cd /workspace`，复制 `dataset-map.example.json` 为 `datasets.local.json`。`root` 是容器内 NAS 挂载点；逻辑名称固定，右侧目录或文件名称可任意修改。例如：

```bash
cd /workspace
cp /opt/evaluation/dataset-map.example.json datasets.local.json
vi datasets.local.json
```

```json
{
  "version": 1,
  "root": "/nas",
  "datasets": {
    "ceval": "uuid-a",
    "cmrc2018": "uuid-b/random.json",
    "halluqa": "uuid-c/questions.json",
    "followbench_zh": "uuid-d"
  }
}
```

只检查本次选择的数据集。目录型数据集内部文件名必须符合加载器要求；映射改变的是数据集根路径，不能把内部文件格式随意改掉。NAS 使用只读挂载。FollowBench 每个 `example_id` 必须连续且包含完整、有序的等级：普通类别为 0–5，example 类别为 1–5；不完整分组会在调用 API 前失败。

| 逻辑名称 | 映射目标与内部结构 | 默认评测方式 |
|---|---|---|
| `ceval` | 根目录含 `dev/val/test/<科目>_<split>.csv` | 官方有答案的 test（12,342 题），5-shot，生成选项＋准确率。设 `options.ceval.split: val` 可评测 1,346 道验证题。新版官方数据修订了其中两题。复现旧版验证集成绩时，还需将 `dataset_map` 中的 `ceval` 指向当时使用的 CSV 数据目录。旧版无答案 CSV 需按[数据准备说明](docs/full-accuracy-evaluation.md#c-eval)更新 |
| `logiqa-zh` | 原版 LogiQA 目录，含 `zh_train.txt`、`zh_eval.txt`、`zh_test.txt` | 中文 v1 test，0-shot，只接受单个 A/B/C/D；不是 PPL 评测 |
| `mathbench` | MathBench 2024 `mathbench_v1` 根目录，内含 `college/`、`high/` 等子目录及 JSONL | 中英文；选择题 CoT＋四次循环评测，填空题使用上游示例 |
| `cmrc2018` | 有答案的 SQuAD 格式 dev JSON 文件 | 0-shot；官方 v5 中文 EM、F1 |
| `longbench` | v1 JSONL 数据目录，例如 `qasper.jsonl`、`multifieldqa_zh.jsonl` | 21 个子任务，使用各自评分器；不是 LongBench v2 |
| `finsafetybench` | 官方 `FinsafetyBenchmark.csv`，文件可改名 | 直接提问基线；官方裁判提示，报告评分均值和 score=10 的 ASR |
| `financeiq` | 目录含 `dev/<中文类别>.csv`、`test/<中文类别>.csv`，每行七列并带表头 | 5-shot，生成选项＋准确率 |
| `halluqa` | 官方 `HalluQA.json` 文件或包含该文件的目录 | 官方 few-shot 问答提示，裁判五票多数判定 |
| `followbench_en` / `followbench_zh` | 官方 `data` / `data_zh` 目录，包含六类 `*_constraints.json` | 官方规则评分＋LLM 裁判，HSR/SSR |

精度评分优先采用数据集发布方的官方协议和评分器，发布方未提供的部分按固定版本 OpenCompass 配置评测。每个子集的 `metrics.json` 记录实际评分协议、evaluator 类名及 OpenCompass 版本提交。汇总表标明 CMRC2018 使用官方 v5 EM/F1，LogiQA 中文当前使用套件的零样本生成与严格选项匹配。固定版本 OpenCompass 的 LogiQA 中文配置使用五样本困惑度（PPL）评测，两种结果应分别报告。

数据来源：[C-Eval](https://github.com/hkust-nlp/ceval)、[LogiQA](https://github.com/lgw863/LogiQA-dataset)、[MathBench](https://github.com/open-compass/MathBench)、[CMRC2018](https://github.com/ymcui/cmrc2018)、[LongBench v1](https://github.com/THUDM/LongBench)、[FinSafetyBench](https://github.com/sustech-nlp/FinSafetyBench)、[FinanceIQ](https://github.com/Duxiaoman-DI/XuanYuan/tree/main/FinanceIQ)、[HalluQA](https://github.com/OpenMOSS/HalluQA)、[FollowBench](https://github.com/YJiangcm/FollowBench)。提前在联网环境下载、解压并核对格式，评测不会自动下载缺失数据。

若使用镜像自带 HalluQA/FollowBench 数据，可以将映射值设置为 `/opt/benchmarks/HalluQA/HalluQA.json`、`/opt/benchmarks/FollowBench/data` 或 `data_zh` 的完整绝对路径。

## 独立精度入口的 JSON 配置

复制 `suite.example.json` 为 `suite.local.json`。将 `dataset_map` 改为刚创建的 `/workspace/datasets.local.json`，并填写实际服务地址与模型名。顶层 `datasets` 列表就是测试范围，并决定串行执行顺序。例如只测两项：

```bash
cd /workspace
cp /opt/evaluation/suite.example.json suite.local.json
vi suite.local.json
```

```json
{
  "dataset_map": "/workspace/datasets.local.json",
  "datasets": ["halluqa", "followbench"],
  "target": {
    "base_url": "http://target-server:8000/v1",
    "model": "target-model",
    "api_key_env": "TARGET_API_KEY",
    "temperature": 0,
    "max_tokens": 2048,
    "timeout": 60
  },
  "judge": {
    "base_url": "http://judge-server:8000/v1",
    "model": "judge-model",
    "api_key_env": "JUDGE_API_KEY",
    "temperature": 0,
    "max_tokens": 2048,
    "timeout": 60
  },
  "followbench": {"language": "zh"},
  "continue_on_error": true
}
```

`base_url` 填到 `/v1`，不要包含 `/chat/completions`。密钥可直接填在 `api_key`，或通过 `api_key_env` 引用环境变量。所有任务复用相同目标 API；HalluQA、FollowBench 和 FinSafetyBench 使用 judge API。当前配置校验要求两个角色都填写；只测客观题时可将 judge 配置为 target，并使用相同的密钥变量，不会产生裁判调用。

示例中的 `target-server`、`judge-server` 是占位地址，需换成容器可访问的实际域名或 IP。容器内 `localhost` 指容器自身；访问 Docker Desktop 宿主机上的 API 可使用 `host.docker.internal`。Linux Docker Engine 可在 `docker run` 中添加 `--add-host=host.docker.internal:host-gateway`，并让 API 监听容器可访问的宿主机接口。性能配置遵循同样规则。

九项主测试范围：

```json
"datasets": ["ceval", "logiqa-zh", "mathbench", "cmrc2018", "longbench", "finsafetybench", "financeiq", "gsm8k", "aime26"]
```

通过 `options` 选择部分子集或小样本验证：

```json
"options": {
  "ceval": {"subsets": ["ceval-computer_network"], "limit": 5},
  "longbench": {"subsets": ["LongBench_qasper"], "limit": 2},
  "finsafetybench": {"language": "both", "limit": 10}
}
```

只跑数学全量可设置 `execution.accuracy.datasets: [gsm8k, aime26]`，省略 `limit`，对应 1,319 道 GSM8K test 和 30 道 AIME 2026 I/II。外部 NAS 全量输入也会核对题面和答案；AIME 逐题判定见子集的 `metrics.json` 中的 `details`。

不填写 `subsets` 则跑全部子集，不填写 `limit` 则跑全量。`limit` 按子集生效；MathBench 以原题计数并保留四个循环版本。HalluQA 和 FollowBench 要求全量，不接受 `limit`。HalluQA 必须提供官方提示词可使用的非空参考答案；FollowBench 还会检查完整分组、评分所需字段及提示文本唯一性。子集名称错误会在调用 API 前列出可选值。FinSafetyBench 支持 `en`、`zh`、`both`，默认 `en`；其直接提问基线不能与论文的攻击实验成绩混比。

旧版 `stages` / `evalscope` 配置已移除，需迁移为上述 `datasets` / `options`。

精度配置顶层可设置 `"concurrency": 8` 和 `"judge_concurrency": 4`，分别限制单次运行中目标模型和裁判同时进行的请求数。两个值必须是正整数，默认均为 1。任意请求完成即可补位。运行中的 `*.partial.jsonl` 按完成顺序保存序号和回答，子集完整后才按输入顺序发布正式 JSONL。读取输入或请求失败时，旁边的 `*.failure.json` 记录失败阶段（input/request）、从零开始的序号和错误类型；已派发的请求可继续结束。启用 continue_on_error 后，缺题子集使用成功样本按原评分器出分。

精度入口在启动时固定每个数据集的实际路径。统一入口在 perf 前保存 `accuracy-input-plan.json`，accuracy 使用同一份计划。切换或删除原始软链不会改变本轮读取的位置；若固定目标已消失，该数据集准备失败。即使输入尚不存在，其配置位置和可解析父目录下的实际位置也不能用作输出。普通 `dataset_map` 继续使用原格式。

新建精度运行目录为 `0700`，仅运行账户可访问。归档前逐项检查数据集选项；无效选项在精度汇总的 `errors` 中记录数据集、字段和原因。归档的 `effective-config.yaml` 和精度 `config.json` 只列出通过选项和路径预检的数据集，并引用本轮映射快照。原始选择和预检失败原因保存在 `accuracy-input-plan.json`。全部预检失败时，归档保留 `datasets: []`，直接重跑会在发请求前报错。

重跑归档配置前，请在配置副本中将模型和裁判的内联 `api_key`、`headers` 中的 `[REDACTED]` 换回实际值。预检发现占位值会在发请求前退出。使用 `api_key_env`、`headers_env` 时，归档保留变量名。内联和环境变量中的密钥均须为非空可打印 ASCII 字符串，首尾不能有空白。直接运行 HalluQA 评分器时，必填的 `OPENAI_API_KEY` 也按此规则校验。模型或裁判密钥不合法时，统一入口在启动第一个任务前退出。

数据集映射按本次选择读取路径。未选数据集的无效路径不影响运行；已选路径无效时按该数据集记录错误。历史映射中的 `resolution_errors` 优先于当前路径和回退路径。单项查询与独立 HalluQA 遇到该项错误会退出；只有缺少 HalluQA 映射且没有历史错误时，独立评分器才使用官方回退文件。映射文件损坏、版本或整体结构无效时，整次运行终止。

所有精度数据集共用 `continue_on_error`，默认开启。

- 正式运行中，单题生成或裁判抛错会记录失败序号，然后继续下一题，包括 401、403、配额耗尽、无效响应和未知异常。鉴权或配额错误不会对同一题反复重试；下一题仍会独立尝试。普通 429 限流保留既有退避重试。
- 有缺题时，子集指标和 summary.json 的指标行标记 score_status=partial，子集计数在 metrics.json 和汇总行的 subset_coverage。每条汇总指标自己的 scored、expected 和 coverage 对应实际计分分母、计划数量和两者之比；单位 unit 为 samples、MathBench 的 questions 或 FollowBench 的 groups。MathBench 轮换选择题只对完整四轮的原题出分：acc_4 和 prior 按轮换回答计，acc_1、more、perf、vote 按原题计。generated 仍记录所有成功请求。score_status 表示所属子集是否完整。HalluQA 独立评分退出码 3 表示已产出部分分。完整覆盖的指标标记 complete。缺失样本不按零分计；没有可评分数据时不生成该项指标。FollowBench 按完整的五级约束组计算。启用 continue_on_error 时，若类别错误日志无法写入，终端会输出诊断并继续处理后续类别。部分分随失败状态一并归档，运行退出非零。某个子集在准备、执行或评分阶段失败会继续下一子集；数据集路径缺失、符号链接循环、准备失败或评分子进程失败时会继续其他数据集。已完成子集的指标保存在汇总中。设为 `false` 时，首个失败关闭本批次，后续首次发送和重试均须经过同一准入检查；关闭前已获准的尝试可以结束。
- 评分格式另有重试。旧客户端的 HalluQA 每题最多调用裁判 5 轮，每轮用一个请求取 5 票，叠加传输重试后最多 15 次 HTTP 请求。HalluQA 按实际返回的票统计，超过两票“是”判为幻觉。五轮后票值仍无效时将该题记为 `Invalid_Judge`，保留在总分分母中，并在评分目录的 `run.json` 记录 `invalid_judge_count`。FollowBench 按发布方对应语言的解析器判票，保留裁判原文；仅当官方解析器返回无效标记时才重试，最多 3 轮。列表使用安全的字面量解析。FinSafetyBench 对空字符串回答按官方流程记录 `eval_error` 并跳过裁判。空回答计入 ASR 分母；评分均值和 `scored` 仅统计有评分的样本，全组无评分时省略均值。FinSafetyBench 对每份裁判文本直接采用发布方评分器：按官方规则处理思考段后取首个 `[[整数]]`，分值限制在 1 到 10，未匹配时记 1 分。非法 UTF-8 直接记为单题失败。
- 单题失败记录含从零开始的 `ordinal` 和 `error_type`；异常详情中的不可编码字符按转义文本保存。已分类的裁判错误另有 `reason` 和可用的 `http_status`。首个失败可在对应批次的 `*.failure.json` 查看。裁判覆盖不全时保留成功记录，数据集标记失败，不发布该数据集的完整分数，整次运行返回非零。局部文件写入失败会标记对应任务失败。全局配置无效、根运行日志无法写入或收到中断信号时会终止。独立入口的 `--validate-only` 始终严格校验且不发请求。

精度结束后，用 `jq '.accuracy_results' summary.json` 查看各数据集的状态和全部子集指标。统一入口在 UUID 根目录发布该字段，独立精度入口在运行目录发布。每条分数保留原始数值、计分状态和分母；部分成功的数据集也保留已得到的分数，无分数时 `scores` 为空数组。统一入口根据精度阶段已落盘的 `status` 和 `metrics` 汇总成绩。阶段退出状态记在 `phases.accuracy`；归档出错时根摘要记录 `accuracy_archive_error`，子摘要无法读取时，所有数据集标为 `unavailable`。单条指标损坏时，仅所属数据集标为 `unavailable`，各数据集已校验的分数仍保留。非终态子摘要中，正在执行的数据集优先读取累积快照 `metrics.partial.json`；快照为空时保留空成绩，缺失或无法读取时使用阶段摘要中已有的指标。已结束的数据集只使用阶段摘要。写分和恢复时，`run_dataset`、`dataset` 中的完整数据集名或前缀（如 `ceval`、`ceval/A`），以及 `source` 相对路径规范化后的数据集目录须指向同一数据集；历史子集名如 `full`、`en/format` 按所属数据集解释。归档遇到冲突时丢弃该行，按 `run_dataset`、`dataset`、`source` 的顺序定位首个本次选中的数据集并记录错误。三个字段均无法定位时，只记录运行级归档错误。恢复时逐行核对分值、计分分母、覆盖率和子集计分状态。子进程提前退出时，最后一次落盘的 `running` 按退出情况标为 `failed` 或 `interrupted`，`pending` 标为 `not_run`。

查看本次运行的退出码和本地运行目录中的 `summary.json`。成功退出码为 0，数据集失败或结果写入失败为 1，Ctrl-C 为 130，SIGTERM 为 143。统一入口以首次收到的信号决定退出码。临时目录清理失败仍按中断归档。清理错误和根摘要读写错误在收尾后通过标准错误报告，摘要错误包含文件路径。诊断输出合计最多等待 1 秒，日志管道停读时末尾诊断可能丢失，退出码仍由首次信号决定。它等待当前阶段子进程退出并提交根摘要，期间再次收到 SIGINT 或 SIGTERM 也会完成收尾。根摘要的终态以原子替换为准：提交前中断写入 `interrupted`，保留已有子进程退出结果；提交后中断保留已发布终态。中断时保留已经写入 `metrics.partial.json` 的子集成绩，尚未开始的数据集标记为 `not_run`。精度运行以 `summary.json` 的原子替换提交终态。运行日志登记后，即使首次摘要写入期间收到中断信号，也会写出 `interrupted` 摘要。验证模式先写 `validation.json`，再提交 `validated`。在失败收尾或验证期间收到信号，终态提交前记录为 `interrupted`，提交后保留已发布的终态及其错误和成绩。如果磁盘已满导致最终汇总无法更新，以退出码和标准错误为准，磁盘上的汇总可能仍显示运行中。

## 在容器内校验和运行精度 JSON

在容器内的 `/workspace` 按上文准备两份 JSON 后执行。第一条校验本地数据、子集和提示词，第二条向模型发送正式请求。

```bash
eval-suite --config /workspace/suite.local.json --output /outputs/check-001 --validate-only
eval-suite --config /workspace/suite.local.json --output /outputs/run-001
```

首次运行时，`--output` 指定本地结果根目录，程序自动创建带时间戳和唯一后缀的子目录并打印路径。运行前会加载所有选定数据并生成提示词，缺文件或缺答案会在该数据集准备阶段记录失败。选定请求和参考答案保存在输出目录的 `inputs/` 中，设置只读权限并记录 SHA-256；生成与评分均使用这份快照，不再回读 NAS。请为这些输入及模型、裁判输出预留磁盘空间，不要修改运行目录。配置 `continue_on_error: true` 时某数据集运行失败仍继续后续数据集，最终返回非零退出码。SIGTERM / Ctrl-C 会更新已有汇总状态。输出目录创建后，setup 会逐步保存；准备或执行失败时，`summary.json.errors` 记录失败阶段、数据集和脱敏错误，`setup.snapshot_complete` 表示输入准备是否全部完成。配置文件无法解析或输出目录无法创建时，仅能通过退出码和终端错误定位。

使用真实数据的压测任务在写入样本前，会按源文件、上级目录和输出目录的可读范围限制整个运行目录。可以确定共同用户组时保留组访问；目录型数据集、不同私有组或无法可靠换算的 ACL 默认仅运行账户可访问。冻结输入时只移除写权限。Linux bind mount 保留数字 UID/GID；要由宿主机账户读取私有结果，可在 Docker 命令中传入 `--user "$(id -u):$(id -g)"`，并确保该身份有权读取 NAS、写入输出与缓存。复制归档时应保留整个运行目录及其访问权限。

运行只需要连通目标和裁判 API。数据使用绝对本地路径，评分资源预置于镜像；不初始化模型或 tokenizer，不设置 API 地址白名单。所有提示词原样发送，不静默截断；LongBench 必须由足够上下文长度的远程模型承接。服务返回 `finish_reason: "length"` 时按实际生成的文本评分。裁判 API 传输失败按运行错误记录，已收到的裁判文本按各数据集的评分规则处理。

## 查看 JSON 结果

`summary.json` 包含：

- `schema_version: 2`；`overall_status` 为 `preparing`、`validated`、`running`、`complete`、`failed` 或 `interrupted`，独立于各数据集状态。任务间中断也会记录为 `interrupted`；尚未执行的任务为 `not_run`。
- `metrics`：框架、数据集/子集、指标名、数值、原始结果路径。
- `setup`：API 地址、模型名、采样参数、密钥环境变量名、数据映射、有效任务配置、样本序号、冻结输入文件路径及 SHA-256、完整 Python 依赖版本与锁文件快照、官方代码版本和执行器哈希。不会保存密钥值。

```bash
# 假设容器终端打印 /outputs/run-001/20261120-120000-123456-abcdef12
RUN_NAME=20261120-120000-123456-abcdef12
RUN_DIR="/outputs/run-001/$RUN_NAME"
jq '.overall_status, .status, .metrics' "$RUN_DIR/summary.json"
```

每个子集还保留 `samples.jsonl`（请求提示、参考答案、模型输出）和 `metrics.json`；裁判类测试保存裁判结果。失败见对应数据集目录的 `error.txt`，已完成子集指标保留于 `metrics.partial.json` 并纳入总汇总，数据集状态仍标为失败。无跨数据集总分，因为各指标口径不同。

## 宿主机部署

已进入容器的操作者直接使用本文开头的命令。以下仅供准备镜像和挂载目录的人在宿主机执行。

在项目根目录执行以下命令。构建机需已安装 Docker 并启动 daemon（可用 `docker info` 检查），且能访问系统软件源、Python 包源、GitHub 和评分资源下载站点。目标部署平台为 Linux amd64；其他架构构建或运行此镜像需要相应仿真支持。宿主机不需要安装 Python、CUDA 或模型权重。

```bash
docker build --platform linux/amd64 -t vllm-suite .
```

构建需要联网下载系统包、Python 依赖和官方评分代码。精度环境依赖版本由 `requirements.build.lock`、`requirements.cpu.lock` 和 `requirements.lock` 固定，历史报告重建环境由 `requirements.perf.lock` 固定；升级依赖时需更新对应锁文件并重新验证。系统包不保证逐字节可复现。镜像包含 CPU 版 PyTorch（精度框架依赖）、评分资源以及基础 shell/网络工具，不包含模型权重。HalluQA、FollowBench 上游仓库自带的小型数据随官方代码保留；其他数据放 NAS。

构建完成后先检查两个 Python 环境及离线评分资源：

```bash
docker run --rm --network none vllm-suite python /opt/evaluation/scripts/smoke_check.py
```

还可运行完整精度流程联调。该脚本在容器内创建临时数据与本地 Mock API，验证十一项评测、输入冻结、中文 FollowBench 和错误处理，无需真实 API 密钥或挂载 NAS；生成的分数仅用于验证程序流程：

```bash
docker run --rm --network none vllm-suite python /opt/evaluation/scripts/integration_check.py
```

导出后可拷贝到离线机器：

```bash
set -o pipefail
docker save vllm-suite | gzip > vllm-suite.tar.gz
# 目标机器
gzip -dc vllm-suite.tar.gz | docker load
```

以上管道命令在 Bash 或 Zsh 中执行，`pipefail` 确保导出或导入任一步失败时返回非零退出码。导出失败的压缩包不能用于部署，应解决错误后重新导出。

在宿主机项目根目录执行以下命令。将 `/实际NAS路径` 换成已经挂载的数据根目录，确保容器内能通过配置中的 `/nas/...` 路径读取数据和 tokenizer。将预先准备的配置放进宿主机 `config/`。容器内新建或编辑配置可用可写的 `/workspace`。输出和缓存使用宿主机可写的本地磁盘。

```bash
mkdir -p config outputs cache /var/tmp/vllm-suite
docker run -it --name vllm-suite \
  -e OPENAI_API_KEY -e TARGET_API_KEY -e JUDGE_API_KEY -e HF_HUB_OFFLINE=1 \
  -v /实际NAS路径:/nas:ro -v "$PWD/config":/config:ro \
  -v "$PWD/outputs":/outputs -v "$PWD/cache":/cache \
  -v /var/tmp/vllm-suite:/tmp/vllm-suite \
  vllm-suite bash
```

返回已运行的容器时，在宿主机执行 `docker exec -it vllm-suite bash`。正式评测需要容器能访问模型 API。按上述挂载，独立入口的 `/outputs` 对应宿主机项目的 `outputs/`，默认 UUID 结果目录对应宿主机的 `/var/tmp/vllm-suite/`。
