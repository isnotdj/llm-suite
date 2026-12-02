# 在容器内运行性能压测

当前目录有压测用的 `.vllm.conf` 时，直接在容器终端执行 `vllm-suite`，结果在本次 UUID 目录的 `perf/`。[只跑压测](../README.md#只跑压测) · [全参数 YAML](examples/vllm.full.conf)

随机数据由客户端生成，只需准备 tokenizer。对话压测用 ShareGPT，代码编辑压测用 InstructCoder。下载命令和容器内试跑配置见文末的[压测数据准备步骤](#压测数据准备)。

## 用 JSON 发起独立压测

下面的命令均在已启动的容器内执行。镜像提供 vLLM 0.34.0 官方客户端。把与服务匹配的 ModelScope tokenizer 目录和可选数据集只读挂载在 `/nas`，将本地结果盘挂载到 `/outputs`。[宿主机部署](../README.md#宿主机部署)

**四阶段压测。** 首次使用时，复制镜像里的示例到可写目录，编辑 `vllm_bench_serve` 的 `model`、`tokenizer`、`base_url` 和 `endpoint`。例如 JSON 中使用 `http://target-server:8000` 搭配 `/v1/chat/completions`。需要鉴权时，在当前容器 shell 设置 `OPENAI_API_KEY`。

```bash
cp /opt/evaluation/perf.example.json /workspace/perf.json
vi /workspace/perf.json
perf-suite --config /workspace/perf.json --output /outputs --validate-only
perf-suite --config /workspace/perf.json --output /outputs --stage all
```

**单次官方压测。** 使用原生示例，按实际服务填写同样的连接参数，并设置请求数和并发。在容器内执行：

```bash
cp /opt/evaluation/perf.native.example.json /workspace/perf.native.json
vi /workspace/perf.native.json
perf-suite --config /workspace/perf.native.json --output /outputs
```

独立单次压测默认写入 `vllm-result.json` 和 `vllm-report.txt`。上述示例在 `vllm_bench_serve` 中设置了 `"save_result": true`，会额外将官方导出写入本次运行目录的 `exports/`。`save_detailed` 控制逐请求明细。两种独立运行都会打印 `/outputs` 下的新时间戳目录。已挂载配置时，命令中的 `--config` 可直接指向对应的 `/config/*.json` 文件。

公共官方参数集中在顶层 `vllm_bench_serve`。profile 的 `header` 按名称逐项覆盖公共请求头，同名忽略大小写，其余继承。每个 `profiles[]` 有独立名字和可选的同名参数块，可覆盖数据集、种子、采样参数和长度。示例第一档随机输入 4096 tokens，官方输出长度参数 1536。实际输出受服务的 EOS 行为影响。真实数据按官方数据源的采样和长度规则配置，例如 ShareGPT 使用 `dataset_name: "sharegpt"` 和容器内的 `dataset_path`，同时移除随机数据专用参数。

IPv6 连接可写 `--host ::1 --port 8000` 或 `--host '[::1]' --port 8000`。填写完整 URL 时，地址需加方括号，例如 `--base-url 'http://[::1]:8000'`。

random、random-mm、random-rerank 和 prefix_repetition 由客户端生成样本，须省略 `--dataset-path`。使用 `random-rerank` 并开启 `--no-reranker` 时，`--num-prompts` 和 `--random-batch-size` 都至少为 2。
timed_trace 使用 `openai` 或 `vllm` completions 后端。
openai-embeddings-chat、openai-embeddings-clip 和 openai-embeddings-vlm2vec 每次接收一段对话；使用 random 时 batch size 设为 1。
random 配合 vllm-rerank 时，每批首条为 query，其余为文档，尾批也须至少两条。
timed_trace 以及使用 OpenAI 兼容生成后端的 random、random-mm 会自动开启 `ignore_eos`，各轮 `setup.json` 记录生效的选项值。

`--validate-only` 只做静态配置检查，包含各档官方参数、编排约束以及 `metadata` 的 `KEY=VALUE` 格式。所有档位合并公共参数后，先按最终 URL 和后端校验，再启动第一个档位。分阶段只接受生成请求；以 `/v1/embeddings` 结尾的 URL 使用单次模式。单次运行 custom、custom_audio、custom_image、spec_bench 和 speed_bench 时，`--num-prompts 0` 或负数表示选取全量记录。单次 timed_trace 使用 `--no-self-timed`（独立 JSON 可写 `"self_timed": false`）关闭轨迹定时。单次压测的 `--max-concurrency` 须为正整数，省略表示客户端不设并发上限。压测将最终服务地址的协议名转为小写并去掉末尾斜杠，模型请求和 profiler 共用该地址。`--endpoint` 填纯路径，例如 `/v1/chat/completions`。vLLM 0.34.0 压测遇到查询串或片段时会在预检报错。有限请求速率下，`--burstiness inf` 表示按固定间隔发流。此时 `vllm-result.json` 将 burstiness 保存为字符串 `"inf"`，原生导出保留 vLLM 的表示。`burstiness` 必须大于零，任一档配置无效都会在首次发流前报错。仅生成请求支持 `--goodput`，延迟阈值须为有限非负数（毫秒）。`--random-batch-size` 默认为 1，单次 random embeddings、random 配合 vllm-pooling 或 vllm-rerank和 random-rerank 可设置大于 1 的批大小。Responses 后端的路径以 `/responses` 结尾。分阶段运行需要 tokenizer 计算 TTFT、TPOT。启用时间线时，`--timeline-itl-thresholds` 填两个逗号分隔的毫秒数，如 `25,50`。单次和分阶段均可单独导出 `--plot-timeline` 或 `--plot-dataset-stats` 图表。每轮的 `summary.json` 在 `export_files` 中记录实际导出文件的相对路径、大小和 SHA-256。百分位取值范围为 0 到 100（含两端）。官方默认百分位指标为 ttft,tpot,itl。embeddings 默认输出 e2el。单次升压需同时设置策略、起始和结束 RPS，满足 0 < 起始 RPS ≤ 结束 RPS；--request-rate 保持默认 inf。随机多模态数据集 `random-mm` 需要 `openai-chat` 后端。ShareGPT 需要配置本地 `dataset_path`，分阶段模式要求关闭 `trust_remote_code`。镜像构建使用同一检查。正式运行才固定输入、加载 tokenizer、抽取样本和连接 API。配置快照中的 `--metadata` 项会脱敏。vLLM 按官方行为将实际 metadata 写入原生结果和可选导出，请只传入可随结果共享的标签。

分阶段修改输入长度（包括 --input-len）须显式配置 profiles。通用长度和对应数据集长度填写不同值时，阶段预检会指出冲突档位。--num-warmups 和 --probe-request-rate 在分阶段仅接受 0。引用外部音频文件的 custom_audio 使用 single。

使用本地 `custom_audio` JSONL 时，保留默认的 tokenizer 初始化。音频聊天使用 `--backend openai-chat --endpoint /v1/chat/completions --enable-multimodal-chat`，请求的 `messages` 会包含 `input_audio`。若加上 `--skip-tokenizer-init`，vLLM 0.34.0 会跳过音频读取，纯文本请求也可能计为成功，此时延迟和吞吐只反映文本负载。音频转写使用 `--backend openai-audio --endpoint /v1/audio/transcriptions`，保持默认关闭的多模态聊天选项，以文件形式上传音频。

单次压测默认跳过就绪探测，可用 `--ready-check-timeout-sec` 指定正数秒数启用。原生重试期限无法中断已经发出的 HTTP 请求。vLLM 0.34.0 的 embeddings 请求体优先使用 --served-model-name，省略时使用 --model。单次转写可使用 `openai-audio` 搭配 HF ASR 或本地 `custom_audio` JSONL，纯文本 random 与音频接口的组合在预检时报错。客户端采样后会检查媒体内容，含图片或视频的 ShareGPT 样本需使用聊天接口；纯文本样本可用于 embeddings。报告中的 `dispatched` 统计通过同源校验、开始 HTTP 发送尝试的正式请求，重定向只计一次，本地组包失败计为 0。

使用 vLLM 0.34.0 压测图片时，`custom_image` 的 `prompt + image_files` 格式默认将图片单独存放。原生 `openai-responses` 后端只将 `prompt` 写入请求的 `input`，这种组合即使请求成功，时延和吞吐也只反映文本负载。对于同样的非空文本和独立图片，原生 `vllm-pooling` 和 `infinity-embeddings` 也只发送文本。要测这种格式的图文请求，请使用 `openai-chat` 和 `/v1/chat/completions`。

vLLM 0.34.0 原生后端负责发流、SSE 解析、成功判定和计时。生成请求沿用数据集提供的请求 ID；random 使用 --request-id-prefix 加样本序号，各轮可重复。就绪探测没有自动生成的 ID。`--random-range-ratio` 可用 `{"input":"0.25","output":"0"}` 分别设置输入和输出的长度变化比例。random 的 `--random-range-ratio` 须满足 `0 ≤ ratio < 1`，所有档位在首次发流前校验。

压测镜像安装 vLLM 的音频依赖、TorchCodec 和 FFmpeg。构建时断网，用相同的本地 WAV 和 mock 服务对照原生客户端与套件的上传及结果。验证要求原生客户端与套件都成功返回转写文本。

| 阶段 | 每个长度档的官方调用 |
|---|---|
| `connectivity` | 1 次，1 个请求，并发 1。所有长度档联通成功后才进入下个阶段。 |
| `scan` | 对 `concurrency` 中每个 C 调用一次，发送 C × `requests_per_concurrency` 个请求，倍率默认 10。 |
| `overload` | 对 `overload_concurrency` 中每个 C 连跑三轮；每轮一次调用，恰好 C 个请求，并发上限 C。单独运行时直接使用过载列表。 |
| `soak` | 先运行本次 scan，然后在选出的并发下做一次官方 benchmark，发 `soak_requests` 个请求，默认 1000。报告记录实际耗时。 |

顺序为所有档的 connectivity → 所有档的 scan → 所有档的 overload → 所有档的 soak；单阶段运行只执行指定阶段及其前置阶段。正式运行在首次探测前检查全部配置中的本地绝对输入路径。

每次调用均设置 `request_rate=inf`、`ready_check_timeout_sec=0`，并关闭 profiler。项目等全部请求结束、官方结果与阶段汇总落盘后，才启动下一次调用。短采样会在该次发流前报错。编排拥有的参数（请求数、并发、速率、就绪检查、ramp-up 和 profile）不要放进官方参数块。分阶段 random 数据集每次调用根据传入参数和时间戳的哈希生成不同的 seed，覆盖配置值；实际 seed 记录在各轮 `setup.json` 的 `options.seed` 中。其他数据集和单次原生压测使用配置的 seed。服务端实际能同时执行的请求数取决于其调度。

scan 以官方 P95 TTFT、TPOT 满足 `slo` 且请求全部成功的档位为候选，在输出吞吐达到候选峰值 95% 的档位中选最小并发。soak 同样检查这两个 SLO。没有候选时跳过 soak，返回非零。成功的单 token 响应照常计入吞吐。阶段汇总的 `requests.tpot_samples` 统计官方输出长度大于 1 的样本数，零样本时该档无法通过 TPOT 验收。使用 `prefix_repetition` 时联通探测只用一个前缀，正式计数必须为所配置前缀数的正整数倍，以保证官方采样恰好返回计划请求数。阶段模式在官方指标选项中补充 P95、TTFT、TPOT，适用于文本生成后端。

联通阶段只检查请求是否完成。若官方报告给出微小负 TPOT，保留原值。scan 和 soak 的 `acceptance` 记录具体原因，例如 `unusable_p95_tpot_ms`、`no_tpot_samples` 或 `slo_exceeded`。该 scan 档退出候选，soak 则记录 `failed_acceptance`，请求成功数仍按官方结果统计。

## 输入如何固定

默认将本地 tokenizer 和数据文件复制到时间戳目录的 `inputs/`，保留相对布局，跳过常见模型权重。复制前先为所有 profile 绑定输入版本。同一个配置路径只解析一次；即使 NAS 上的 latest 符号链接随后切换，各档仍复用同一份资源。根 setup.json 的 inputs.resolved_paths 可核对这些绑定。程序核对复制前、复制后和副本的文件清单及 SHA-256，再发布副本。请预留本地磁盘空间。随机数据固定 tokenizer 和配置，每轮由官方使用该轮 seed 生成请求。运行期间可读取各轮自己的 `summary.json`。

大型输入可以使用顶层可选字段 `"immutable_snapshots": ["/nas/.snapshot/2026-11-24"]`。仅填写由存储系统保证不可变、在整个运行期间可访问的版本路径；普通 NAS 的只读挂载仍使用默认复制方式。零复制模式会记录已解析的快照路径，版本保证由存储端提供。需要跨文件事务一致性的输入应使用存储快照。

分阶段运行要求本地 tokenizer；配置里的外部 tokenizer 文件覆盖和自定义 tokenizer 代码需用单次模式。ShareGPT 在发流前逐条检查媒体引用。非空 image、video 必须为路径字符串；多个 profile 复用同一份固定数据时只检查一次。ShareGPT 的外部图片或视频必须是目标服务也能访问的不可变快照绝对路径。HF 文本数据使用本地自包含的数据目录和官方 `hf_name`，支持 InstructCoder、MTBench、AIMO、NextEditPrediction、MLPerf 适配器。需要其他 HF 适配器或远程资源时使用单次官方模式。

## 报告、单次运行与迁移

独立入口的分阶段报告位于打印的时间戳目录，统一入口的分阶段报告位于本次 UUID 目录的 `perf/`。完成后直接打开根目录 `vllm-report.txt` 即可依次阅读各轮原文，`vllm-reports.json` 提供对应的文件索引。根目录 `summary.json` 记录每档的阶段、选定并发、请求数、状态和报告路径。例：`4k/overload-c192-r2/vllm-report.txt` 是第二轮官方终端报告，旁边的 `vllm-result.json` 是官方返回的指标，`setup.json` 记录生效参数。启用 `save_detailed` 会在原生 JSON 中保留逐请求明细。中断返回 130，已完成轮次仍可读取。

启用原生导出时，每轮在发流前将主导出的相对路径写入该轮 `setup.json`。重建会核对主文件是否在导出清单中，并校验清单内文件的摘要。新归档还在导出成功时提交整份清单的 SHA-256，绑定本轮测量与实际生成的全部附件。缺少条目或清单摘要时归档校验失败。旧归档沿用原格式的校验能力。合并报告和解析指标使用本次读取并校验的原始字节。

每个 profile 最后一档 scan 结束后，程序将本次运行标识、profile、scan 序号、选定并发、SLO 与吞吐比例写入 `<profile>/selection.json`，附 SHA-256 用于检查意外改写。soak 使用这次决定；已提交的空值表示没有合格档。缺失或无效的决定会阻止 soak 发流。

首次发流前，根目录 `setup.json` 保存阶段顺序、请求数、选档规则和输入来源。每轮先提交 `measurement_status` 和已有官方产物，再执行可选导出。`export_status` 单独记录导出结果。导出失败会停止后续流量，已经生成的文本和 JSON 仍进入索引。已提交且通过校验的 soak 仍按实测指标填写 `acceptance` 和 `soak_status`，导出错误单独体现在 `export_status` 和整次运行的失败状态中。

重建时输入包含本次分阶段 `setup.json` 的目录。根报告损坏、缺失或进程被强杀后，可在容器内执行：

```bash
read -r -p "输入本次分阶段压测的实际运行目录: " run_dir
perf-suite --report-only --output "$run_dir"
```

重建按启动配置展开应执行的轮次，再核对保存的计划。缺少必跑轮次会反映在总状态中。SLO 和吞吐量取自已校验的官方 `vllm-result.json`。新运行会将各轮脱敏后的 setup.json 摘要、TPOT 有效样本数等观测计数，与运行标识、轮次和官方结果绑定校验；配置缺失或更改时，该轮不能作为完整测量或可信选档依据。旧运行仍按其原有格式校验，不追溯提供配置完整性保证。包含新式配置摘要的轮次与旧版运行计划冲突时，重建会标记该轮无效。这些摘要用于发现意外损坏，不提供防篡改认证。其他运行的错误记录会产生警告；最终汇总发布时收到中断，本次运行会记录为 `interrupted`。

轮次目录、摘要、报告、结果文件或新版 setup.json 使用符号链接时，该轮标为 `invalid_stage_record`，其余轮次继续汇总。读取单轮摘要、报告、结果或配置失败时，报告记录该轮错误并继续；根报告发布失败时，重建命令返回非零。启用原生导出后，`export_status` 记录执行结果，`export_integrity` 记录归档校验结果。新运行使用相对路径和 SHA-256，整个目录搬迁后仍可核对；缺失、损坏或非法的导出记录会使总报告标为失败。v5 报告根据校验通过的本轮 `setup.json` 判断是否请求了导出。只要 `options.save_result` 或 `options.append_result` 为真，或 `plot_exports` 非空，`export_requested` 就为 `true`。仅开启 `--plot-timeline` 或 `--plot-dataset-stats` 也属于请求导出。导出状态与配置矛盾，或完成导出却缺少文件清单时，`export_integrity` 为 `invalid`，总状态为失败，测量结果仍可读取。此前格式缺少清单时显示 `unverified`，可定位的旧文件缺失时显示 `missing`。

重建只读取本地计划、阶段记录和官方产物，运行时的 NAS、密钥和 API 都无需提供。`not_started_or_unrecorded` 表示计划中有该轮但没有启动证据，`unconfirmed` 表示对应操作没有可确认的提交记录。根报告可重复生成；重建命令返回成功表示报告已生成，压测结论看 `summary.json` 的 `overall_status`。

新运行先按根计划中的 run_id 和 sequence 核对轮次归属，并检查已完成轮次的并发和请求数。错放的轮次显示 `round_mismatch`，可在原目录检查，其结果从汇总报告及索引排除。

排查报告时可查看以下字段：

| 字段 | 如何解读 |
|---|---|
| `request_count_status` | `final` 为最终计数，`partial` 为退出时已观察到的计数，`unknown` 表示只能确认已持久化的部分。数值 `null` 表示无法确认。v4/v5 已提交测量要求计数状态为 `final`。缺失或冲突时保留已记录的计数，该轮标为 `invalid_stage_record`，取消该轮验收；受影响的历史选档保留并发值，证据标为 `unconfirmed`。 |
| `selection_status` | 新运行的 `committed` 表示已提交决定，`unconfirmed` 或 `invalid` 表示决定无法确认。旧运行显示 `not_recorded`，可以直接看 soak 的实际并发。 |
| `selection_rules_status` | `verified` 表示规则与提交的决定一致。规则不同为 `mismatch`，总报告失败，保留历史并发，不给出新的 scan 或 soak 验收结论。旧决定缺少规则显示 `not_recorded`，保留实测状态和已提交并发。需要选档决定的运行在决定缺失、损坏或无法核对规则时，已完成的 soak 验收显示 `unconfirmed`。 |
| `selection_evidence` | 已提交决定的 scan 依据全部通过校验时为 `verified`。依据缺失、错放或损坏时为 `unconfirmed`，具体轮次记录给出原因，历史选档值仍保留。 |
| `measurement_status` | 已提交的测量结论。即使后续归档损坏仍可读取。 |
| `artifact_integrity` | 分别给出文本和 JSON 的状态。新测量按文件名、字节数和 SHA-256 校验，`corrupt` 或 `missing` 会影响整体状态。无历史摘要的已有文件显示 `unverified`。 |

运行级错误保存在根目录 `run-error.json`，重建后的 `summary.json` 包含相同的档位、阶段、操作与原因。整个结果盘不可写时，请保留容器 stderr；离线重建将无法确认的停止原因标为 `unconfirmed`。

单次官方 benchmark 继续使用仅含 `vllm_bench_serve` 的 `perf.native.example.json`，可自行指定 `num_prompts`、`request_rate`、`max_concurrency` 等官方参数，启动命令省略 `--stage`。

旧分阶段配置需按新示例迁移：将 `target` 和 `dataset` 改为官方 API 和数据参数，将按时长的 `timing.soak` 改为请求数 `soak_requests`。原来的 `output_target` 是提示词中的建议长度，而 `random_output_len` 是官方随机数据集传给服务的生成预算。旧运行目录仍可用 `perf-suite --report-only --output /outputs/<旧运行目录>` 离线重建；新运行直接保存官方报告。

## 压测数据准备

### 在联网机器下载到 NAS

在可以联网且有 NAS 写权限的机器上执行。将 `NAS_ROOT` 换成容器内 `/nas` 对应的实际宿主机目录。若两边网络隔离，可先下载到联网机器的本地目录，再把整个 `perf-data/` 目录复制到 NAS 根目录。以下命令使用固定的数据版本，下载完成后才将文件改为正式名称。

```bash
NAS_ROOT=/mnt/team-data
DATA_ROOT="$NAS_ROOT/perf-data"
mkdir -p "$DATA_ROOT/sharegpt" "$DATA_ROOT/instructcoder"
```

**ShareGPT 对话数据**使用清洗、切分后的 JSON 文件，约 673 MB。[ShareGPT 上游文件](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/blob/192ab2185289094fc556ec8ce5ce1e8e587154ca/ShareGPT_V3_unfiltered_cleaned_split.json)

```bash
curl -fL --retry 3 \
  'https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/192ab2185289094fc556ec8ce5ce1e8e587154ca/ShareGPT_V3_unfiltered_cleaned_split.json' \
  -o "$DATA_ROOT/sharegpt/sharegpt.json.part" &&
  mv "$DATA_ROOT/sharegpt/sharegpt.json.part" "$DATA_ROOT/sharegpt/sharegpt.json"
```

**InstructCoder 代码编辑数据**使用训练集，约 140 MB。保留文件名 `train.json`，将它放在独立目录中，供 vLLM 的 Hugging Face 数据集适配器读取。[InstructCoder 上游文件](https://huggingface.co/datasets/likaixin/InstructCoder/blob/6a778a720284d6520b56bd03d5c3070930d41071/train.json)

```bash
curl -fL --retry 3 \
  'https://huggingface.co/datasets/likaixin/InstructCoder/resolve/6a778a720284d6520b56bd03d5c3070930d41071/train.json' \
  -o "$DATA_ROOT/instructcoder/train.json.part" &&
  mv "$DATA_ROOT/instructcoder/train.json.part" "$DATA_ROOT/instructcoder/train.json"
```

### 在压测容器中检查并试跑

按部署示例将 NAS 只读挂载到 `/nas` 后，在已启动的容器终端确认两个文件可读且非空。

```bash
for path in /nas/perf-data/sharegpt/sharegpt.json /nas/perf-data/instructcoder/train.json; do
  if test -r "$path" && test -s "$path"; then
    ls -lh "$path"
  else
    echo "请检查 NAS 挂载、文件大小和读取权限：$path" >&2
  fi
done
```

统一入口分阶段压测仅为 random 数据集自动生成 4k、16k、64k 三个输入档，每档输出预算均为 1536 tokens。ShareGPT 和 InstructCoder 需要显式配置 `profiles`。

确认两个文件都可读后，在当前目录的 `.vllm.conf` 中保留已跑通的 `model` 段（含 tokenizer），将 `execution` 换成下面的配置。ShareGPT 的 `--dataset-path` 指向 JSON 文件；InstructCoder 的 `--dataset-path` 指向包含 `train.json` 的目录，`--hf-name` 指定代码编辑适配器。下面的 coding 档使用文本补全接口，适配器在客户端套一次聊天模板。仅开放聊天接口的服务请使用本节末尾的替换配置。

```yaml
execution:
  perf:
    stage: connectivity
    profiles:
      - name: sharegpt
        bench: [--dataset-name, sharegpt, --dataset-path, /nas/perf-data/sharegpt/sharegpt.json,
                --sharegpt-output-len, "128"]
      - name: coding
        bench: [--backend, openai, --endpoint, /v1/completions,
                --dataset-name, hf, --dataset-path, /nas/perf-data/instructcoder,
                --hf-name, likaixin/InstructCoder, --hf-output-len, "128"]
```

```bash
vllm-suite
```

这次按顺序用每份数据各发一个测量请求，输出预算均为 128 tokens。报告分别位于本次 UUID 目录的 `perf/sharegpt/connectivity/` 和 `perf/coding/connectivity/`。两项联通成功后，如需完整四阶段压测，将 `stage` 改为 `all` 再运行。

### 仅开放聊天接口的代码服务

在下载机器上，用 `jq` 将 InstructCoder 的输入与指令拼成原始提示文本。将 JSONL 放在独立目录，保持前面 Hugging Face 训练目录的内容一致。

```bash
mkdir -p "$DATA_ROOT/instructcoder-chat"
jq -c '.[] | {prompt: (.input + "\n\n" + .instruction + " Just output the code, do not include any explanation.")}' \
  "$DATA_ROOT/instructcoder/train.json" > "$DATA_ROOT/instructcoder-chat/prompts.jsonl.part" &&
  mv "$DATA_ROOT/instructcoder-chat/prompts.jsonl.part" "$DATA_ROOT/instructcoder-chat/prompts.jsonl"
```

在容器的 `.vllm.conf` 中用下列条目替换 `execution.perf.profiles` 中的 coding 档，保留 ShareGPT 档。客户端将原始文本放在一条 user 消息中，服务端负责套聊天模板。

```yaml
- name: coding
  bench: [--backend, openai-chat, --endpoint, /v1/chat/completions,
          --dataset-name, custom, --dataset-path, /nas/perf-data/instructcoder-chat/prompts.jsonl,
          --skip-chat-template, --custom-output-len, "128"]
```

0.34.0 对 random 文本会先请求服务的 `/tokenize` 检查客户端与服务端的长度是否一致。服务不提供此路由时，上游打印警告并继续。多 worker 遇到需要随机补 token 的样本时按序回到主进程，短轮次的进程启动开销可能超过节省的采样时间。
