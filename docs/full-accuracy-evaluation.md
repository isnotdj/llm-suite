# 在容器内运行精度评测

只测 CEval 时，按 README 的精度示例填写 `.vllm.conf`，在同一目录执行 `vllm-suite`，结果在本次 UUID 目录的 `accuracy/`。[只跑精度](../README.md#只跑精度)

以下步骤使用独立入口 `eval-suite` 运行全部十一项，包含正式请求前的数据校验。命令均在已启动的容器内执行。需要已挂载的只读 `/nas`、可写的本地结果盘 `/outputs` 和容器可达的模型 API。数据尚未准备时，见文末的 NAS 附录。[宿主机部署](../README.md#宿主机部署)

## 1. 配置数据集

在容器的可写工作目录创建数据映射：

```bash
cat > "/workspace/datasets.local.json" <<'JSON'
{
  "version": 1,
  "root": "/nas",
  "datasets": {
    "ceval": "ceval-exam",
    "gsm8k": "gsm8k/test.jsonl",
    "aime26": "aime26/aime2026.jsonl",
    "logiqa-zh": "logiqa-zh",
    "mathbench": "mathbench_v1",
    "cmrc2018": "cmrc2018/cmrc2018_dev.json",
    "longbench": "longbench/data",
    "finsafetybench": "finsafetybench/FinsafetyBenchmark.csv",
    "financeiq": "financeiq",
    "halluqa": "/opt/benchmarks/HalluQA/HalluQA.json",
    "followbench_en": "/opt/benchmarks/FollowBench/data",
    "followbench_zh": "/opt/benchmarks/FollowBench/data_zh"
  }
}
JSON
```

前九项是相对容器内 `/nas` 的路径；后三项为镜像内的绝对路径。按实际目录调整。

## 2. 配置模型和测试范围

在容器内创建 `/workspace/suite.local.json`，然后修改目标和裁判模型的地址与模型名：

```bash
cat > "/workspace/suite.local.json" <<'JSON'
{
  "dataset_map": "/workspace/datasets.local.json",
  "target": {
    "base_url": "http://目标模型地址:8000/v1",
    "model": "目标模型实际名称",
    "api_key_env": "TARGET_API_KEY",
    "temperature": 0,
    "max_tokens": 2048,
    "timeout": 600
  },
  "judge": {
    "base_url": "http://裁判模型地址:8000/v1",
    "model": "裁判模型实际名称",
    "api_key_env": "JUDGE_API_KEY",
    "temperature": 0,
    "max_tokens": 2048,
    "timeout": 600
  },
  "datasets": [
    "ceval", "logiqa-zh", "mathbench", "cmrc2018", "longbench",
    "finsafetybench", "financeiq", "halluqa", "followbench", "gsm8k", "aime26"
  ],
  "options": {
    "finsafetybench": {"language": "both"}
  },
  "followbench": {"language": "zh"},
  "continue_on_error": true
}
JSON
```

`base_url` 填到 `/v1`，模型名称须与服务暴露的名称一致；密钥通过环境变量传入。HalluQA、FollowBench、FinSafetyBench 需要裁判 API。容器内 `localhost` 指容器自身；服务地址需要能从容器访问。

统一 YAML 的 `model`、`execution.accuracy.judge`，以及独立 JSON 的 `target`、`judge` 都支持直接填写 `api_key` 和 `headers`。例如 `headers: {X-Route: "canary"}`。若改用环境变量，密钥填 `api_key_env`，请求头填 `headers_env`。

不设置 `limit` 和 `subsets` 即选择所列评测的全部样本和子集。FinSafetyBench 使用中英文直接提问基线；FollowBench 一次只能选 `zh` 或 `en`。若两种语言都要测，可先按上述配置运行，再复制一份配置，将 `datasets` 设为 `["followbench"]`、`followbench.language` 改为 `en`，单独运行第二次。

LongBench 会发送长上下文，目标模型必须支持对应上下文长度；程序不会自动截断。服务因达到生成长度上限返回 `length` 时，精度测试使用已生成文本正常评分，裁判回复仍须满足题目的评分格式。全量评测可能耗时较长并产生大量目标和裁判请求，请提前确认服务容量和配额。

精度配置顶层可设置 `"concurrency": 8` 和 `"judge_concurrency": 4`，分别限制单次运行中目标模型和裁判同时进行的请求数。两个值必须是正整数，默认均为 1。任意请求完成即可补位。运行中的 `*.partial.jsonl` 按完成顺序保存序号和回答，子集完整后才按输入顺序发布正式 JSONL。读取输入或请求失败时，旁边的 `*.failure.json` 记录失败阶段（input/request）、从零开始的序号和错误类型；已派发的请求可继续结束。启用 continue_on_error 后，缺题子集使用成功样本按原评分器出分。

精度入口在启动时固定每个数据集的实际路径。统一入口在 perf 前保存 `accuracy-input-plan.json`，accuracy 使用同一份计划。切换或删除原始软链不会改变本轮读取的位置；若固定目标已消失，该数据集准备失败。即使输入尚不存在，其配置位置和可解析父目录下的实际位置也不能用作输出。普通 `dataset_map` 继续使用原格式。

新建精度运行目录为 `0700`，仅运行账户可访问。归档前逐项检查数据集选项；无效选项在精度汇总的 `errors` 中记录数据集、字段和原因。归档的 `effective-config.yaml` 和精度 `config.json` 只列出通过选项和路径预检的数据集，并引用本轮映射快照。原始选择和预检失败原因保存在 `accuracy-input-plan.json`。全部预检失败时，归档保留 `datasets: []`，直接重跑会在发请求前报错。

重跑归档配置前，请在配置副本中将模型和裁判的内联 `api_key`、`headers` 中的 `[REDACTED]` 换回实际值。预检发现占位值会在发请求前退出。使用 `api_key_env`、`headers_env` 时，归档保留变量名。内联和环境变量中的密钥均须为非空可打印 ASCII 字符串，首尾不能有空白。直接运行 HalluQA 评分器时，必填的 `OPENAI_API_KEY` 也按此规则校验。模型或裁判密钥不合法时，统一入口在启动第一个任务前退出。

数据集映射按本次选择读取路径。未选数据集的无效路径不影响运行；已选路径无效时按该数据集记录错误。历史映射中的 `resolution_errors` 优先于当前路径和回退路径。单项查询与独立 HalluQA 遇到该项错误会退出；只有缺少 HalluQA 映射且没有历史错误时，独立评分器才使用官方回退文件。映射文件损坏、版本或整体结构无效时，整次运行终止。

所有精度数据集共用 `continue_on_error`，默认开启。

- 正式运行中，单题生成或裁判抛错会记录失败序号，然后继续下一题，包括 401、403、配额耗尽、无效响应和未知异常。鉴权或配额错误不会对同一题反复重试；下一题仍会独立尝试。普通 429 限流保留既有退避重试。
- 有缺题时，子集指标和 summary.json 的指标行标记 score_status=partial，子集计数在 metrics.json 和汇总行的 subset_coverage。每条汇总指标自己的 scored、expected 和 coverage 对应实际计分分母、计划数量和两者之比；单位 unit 为 samples、MathBench 的 questions 或 FollowBench 的 groups。MathBench 轮换选择题只对完整四轮的原题出分：acc_4 和 prior 按轮换回答计，acc_1、more、perf、vote 按原题计。generated 仍记录所有成功请求。score_status 表示所属子集是否完整。HalluQA 独立评分退出码 3 表示已产出部分分。完整覆盖的指标标记 complete。缺失样本不按零分计；没有可评分数据时不生成该项指标。FollowBench 按完整的五级约束组计算。启用 continue_on_error 时，若类别错误日志无法写入，终端会输出诊断并继续处理后续类别。部分分随失败状态一并归档，运行退出非零。某个子集在准备、执行或评分阶段失败会继续下一子集；数据集路径缺失、符号链接循环、准备失败或评分子进程失败时会继续其他数据集。已完成子集的指标保存在汇总中。设为 `false` 时，首个失败关闭本批次，后续首次发送和重试均须经过同一准入检查；关闭前已获准的尝试可以结束。
- 评分格式另有重试。HalluQA 每题最多调用裁判 5 轮，每轮用一个请求取 5 票，叠加传输重试后最多 15 次 HTTP 请求。HalluQA 按实际返回的票统计，超过两票“是”判为幻觉。五轮后票值仍无效时将该题记为 `Invalid_Judge`，保留在总分分母中，并在评分目录的 `run.json` 记录 `invalid_judge_count`。FollowBench 按发布方对应语言的解析器判票，保留裁判原文；仅当官方解析器返回无效标记时才重试，最多 3 轮。列表使用安全的字面量解析。FinSafetyBench 对空字符串回答按官方流程记录 `eval_error` 并跳过裁判。空回答计入 ASR 分母；评分均值和 `scored` 仅统计有评分的样本，全组无评分时省略均值。FinSafetyBench 对每份裁判文本直接采用发布方评分器：按官方规则处理思考段后取首个 `[[整数]]`，分值限制在 1 到 10，未匹配时记 1 分。非法 UTF-8 直接记为单题失败。
- 单题失败记录含从零开始的 `ordinal` 和 `error_type`；异常详情中的不可编码字符按转义文本保存。已分类的裁判错误另有 `reason` 和可用的 `http_status`。首个失败可在对应批次的 `*.failure.json` 查看。裁判覆盖不全时保留成功记录，数据集标记失败，不发布该数据集的完整分数，整次运行返回非零。局部文件写入失败会标记对应任务失败。全局配置无效、根运行日志无法写入或收到中断信号时会终止。独立入口的 `--validate-only` 始终严格校验且不发请求。

查看本次运行的退出码和本地运行目录中的 `summary.json`。成功退出码为 0，数据集失败或结果写入失败为 1，Ctrl-C 为 130，SIGTERM 为 143。中断时保留已经写入 `metrics.partial.json` 的子集成绩，尚未开始的数据集标记为 `not_run`。如果磁盘已满导致最终汇总无法更新，以退出码和标准错误为准，磁盘上的汇总可能仍显示运行中。

## 3. 校验并运行

先检查数据加载、子集和提示词；此步骤不调用 API，也不需要真实密钥：

```bash
eval-suite --config /workspace/suite.local.json \
  --output /outputs/accuracy-check --validate-only
```

校验通过后，在容器中设置密钥并启动正式评测：

```bash
export TARGET_API_KEY='目标模型密钥'
export JUDGE_API_KEY='裁判模型密钥'

eval-suite --config /workspace/suite.local.json \
  --output /outputs/accuracy-full
```

数据集串行执行；`continue_on_error: true` 时某项失败仍会继续执行后续项，最终返回非零退出码。校验通过仅说明本地准备成功，正式运行还需要 API 连通并正常返回。

HalluQA 裁判运行中收到 Ctrl-C 或 SIGTERM 时，父进程先停止并回收裁判进程组，再将仍处于 `running` 的 `halluqa/score/run.json` 标为 `interrupted`，并更新总报告。若输出盘写入失败，进程仍会被回收，终端会显示写入错误。

## 4. 查看结果

终端会打印新建的运行目录，其路径位于容器内 `/outputs/accuracy-full/`，对应宿主机挂载到 `/outputs` 的本地磁盘目录。保留完整运行目录：

- `summary.json` 的 `accuracy_results` 按所选数据集列出 `status` 和 `scores`。每条分数包含 `subset`、`metric`、`value`，有计分证据时同时列出 `score_status`、`scored`、`expected` 和 `unit`。原始指标行及评分协议保存在 `metrics`。统一入口根据精度阶段已落盘的 `status` 和 `metrics` 汇总成绩。阶段退出状态记在 `phases.accuracy`；归档出错时根摘要记录 `accuracy_archive_error`，子摘要无法读取时，所有数据集标为 `unavailable`。单条指标损坏时，仅所属数据集标为 `unavailable`，各数据集已校验的分数仍保留。非终态子摘要中，正在执行的数据集优先读取累积快照 `metrics.partial.json`；快照为空时保留空成绩，缺失或无法读取时使用阶段摘要中已有的指标。已结束的数据集只使用阶段摘要。写分和恢复时，`run_dataset`、`dataset` 中的完整数据集名或前缀（如 `ceval`、`ceval/A`），以及 `source` 相对路径规范化后的数据集目录须指向同一数据集；历史子集名如 `full`、`en/format` 按所属数据集解释。归档遇到冲突时丢弃该行，按 `run_dataset`、`dataset`、`source` 的顺序定位首个本次选中的数据集并记录错误。三个字段均无法定位时，只记录运行级归档错误。恢复时逐行核对分值、计分分母、覆盖率和子集计分状态。子进程提前退出时，最后一次落盘的 `running` 按退出情况标为 `failed` 或 `interrupted`，`pending` 标为 `not_run`。
- 各子集下的 `samples.jsonl`：提示词、参考答案和模型输出。
- 各子集下的 `metrics.json`：该子集指标。
- 失败时查看相应数据集目录的 `error.txt`，以及 `summary.json` 的 `errors`。

运行使用冻结的输入快照；输出包含样本及模型回答，应按数据权限管理。更多结果字段及评分口径见 [README](../README.md)。

## 附录：在联网机器准备 NAS 数据

在联网且能写入 NAS 的机器上操作。以下 `/mnt/nas` 是示例，请换成实际路径；如果评测机器不能联网，可在联网机器下载后复制到 NAS。

```bash
# 从 vllm-suite 源码根目录开始
export SUITE_ROOT="$PWD"
export DATA_ROOT=/mnt/nas/vllm-suite/datasets
mkdir -p "$DATA_ROOT"
cd "$DATA_ROOT"
```

依次下载。`wget`、`unzip`、`git` 需要在下载机器上可用；下载失败应先解决再继续。以下上游数据可能更新，正式比较时应记录下载版本并固定输入。

### C-Eval

[官方数据与下载说明](https://github.com/hkust-nlp/ceval/blob/main/README.md)。

```bash
# 在联网的数据准备机执行，SUITE_ROOT 指向本项目源码目录。
uvx --from huggingface_hub hf download ceval/ceval-exam --repo-type dataset --revision 617524a00b307ff6f9933702f724131fe12ca7ce --local-dir ceval-parquet
uv run --no-project --with pyarrow python "$SUITE_ROOT/scripts/prepare_ceval.py" ceval-parquet ceval-exam
ls ceval-exam/{dev,val,test}
```

精度评分优先采用数据集发布方的官方协议和评分器，发布方未提供的部分按固定版本 OpenCompass 配置评测。每个子集的 `metrics.json` 记录实际评分协议、evaluator 类名及 OpenCompass 版本提交。汇总表标明 CMRC2018 使用官方 v5 EM/F1，LogiQA 中文当前使用套件的零样本生成与严格选项匹配。固定版本 OpenCompass 的 LogiQA 中文配置使用五样本困惑度（PPL）评测，两种结果应分别报告。

fat 构建会从只读输入按清单复制并校验上述转换命令生成的 156 个 CSV（52 科的 dev、val、test）。fat 发布以当前源码构建的 suite-core 为基础。精度校验阶段从空的 CEval 目录开始，发布层只复制通过校验的数据。缺文件或文件内容发生变化会导致构建失败，日志会列出对应文件名。自定义 NAS 评测仍按配置加载输入。

默认使用带答案的 test。设置 `execution.accuracy.options.ceval.split: val` 可评测所映射数据中的 1,346 道验证题。新版官方数据修订了一题的选项和另一题的标准答案。复现旧版验证集成绩时，还需将 `dataset_map` 中的 `ceval` 指向当时使用的 CSV 数据目录。转换脚本要求目标目录尚不存在；更新已有 NAS 时，先转换到新目录，核验后再切换映射。

### LogiQA 中文 v1

```bash
git clone --depth 1 https://github.com/lgw863/LogiQA-dataset.git logiqa-zh
ls logiqa-zh/zh_{train,eval,test}.txt
```

### MathBench 2024

使用 [OpenCompass 提供的 MathBench 数据包](https://github.com/open-compass/opencompass/blob/main/opencompass/utils/datasets_info.py)：

```bash
wget -O mathbench_v1.zip https://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/mathbench_v1.zip
unzip mathbench_v1.zip -d .
ls mathbench_v1/{college,high}
```

### CMRC2018

使用官方带答案的 SQuAD 格式开发集：

```bash
mkdir -p cmrc2018
wget -O cmrc2018/cmrc2018_dev.json https://raw.githubusercontent.com/ymcui/cmrc2018/master/squad-style-data/cmrc2018_dev.json
```

### LongBench v1

使用 [LongBench v1 官方 JSONL 数据](https://huggingface.co/datasets/THUDM/LongBench)，不是 v2：

```bash
mkdir -p longbench
wget -O longbench/data.zip https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip
unzip longbench/data.zip -d longbench
ls longbench/data/*.jsonl
```

### FinSafetyBench

```bash
mkdir -p finsafetybench
wget -O finsafetybench/FinsafetyBenchmark.csv https://raw.githubusercontent.com/sustech-nlp/FinSafetyBench/main/data/FinsafetyBenchmark.csv
```

### FinanceIQ

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/Duxiaoman-DI/XuanYuan.git xuanyuan-download
git -C xuanyuan-download sparse-checkout set FinanceIQ/data
cp -a xuanyuan-download/FinanceIQ/data financeiq
ls financeiq/{dev,test}
```

### GSM8K 和 AIME 2026 全量测试

在已有的 `.vllm.conf` 中设置 `execution.accuracy.datasets: [gsm8k, aime26]`，省略这两项的 `limit`。每轮共 1,349 题，无需裁判。GSM8K 使用官方英文 test 全部 1,319 题，零样本聊天提示要求以 `#### 数字` 结尾，由 OpenAI 发布的 `is_correct` 评分。AIME 2026 使用 AIME I 和 II 全部 30 题，采用固定版 OpenCompass 的原生零样本提示与 Math-Verify 评分，每题一次生成。

全量运行在发请求前校验全部题面与参考答案，允许 JSON 排版和题目顺序变化。显式设置小于全量题数的 `limit` 可运行自备小样本，此时只校验所选题目的题面和参考答案。AIME 子集的 `metrics.json` 在 `details` 中按 `sample_id` 保存 OpenCompass 原始判定，可与样本记录的 `id` 对应。Math-Verify 对单题解析异常或超时（10 秒）计零分；上游未单列超时标记。请求失败的题目记录在请求失败日志中，仅成功生成的回答有评分明细。

在宿主机精度数据根目录执行以下命令。fat 构建按两个原始 JSONL 的 SHA-256 验证完整试题和参考答案。

```bash
mkdir -p gsm8k aime26
curl -fL https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl -o gsm8k/test.jsonl
curl -fL https://huggingface.co/datasets/math-ai/aime26/resolve/79037aebdb6580008fb960d17cb21fd3099083e3/aime2026.jsonl -o aime26/aime2026.jsonl
```

以上命令从上游拉取数据，不会自动清理下载的压缩包和仓库。解压后如果目录层级与下表不同，应以实际数据根目录为准修改映射，不要改变数据集内部文件结构。

| 逻辑名称 | 相对 `$DATA_ROOT` 的路径 | 必需结构 |
|---|---|---|
| `ceval` | `ceval-exam` | `dev/`、`val/`、`test/` 内为各科 CSV |
| `logiqa-zh` | `logiqa-zh` | `zh_train.txt`、`zh_eval.txt`、`zh_test.txt` |
| `gsm8k` | `gsm8k/test.jsonl` | 英文 test 全部 1,319 道 |
| `aime26` | `aime26/aime2026.jsonl` | 2026 AIME I 和 II，共 30 道 |
| `mathbench` | `mathbench_v1` | `college/`、`high/` 等子目录及 JSONL |
| `cmrc2018` | `cmrc2018/cmrc2018_dev.json` | 带答案的 dev JSON 文件 |
| `longbench` | `longbench/data` | 21 个 LongBench v1 子任务 JSONL |
| `finsafetybench` | `finsafetybench/FinsafetyBenchmark.csv` | 官方 CSV 文件 |
| `financeiq` | `financeiq` | `dev/`、`test/` 内为各类别 CSV |

HalluQA 和 FollowBench 的官方数据已随镜像提供，可直接引用，无需放 NAS。使用自备数据时也可把它们放在 NAS 并修改配置中的数据映射。
