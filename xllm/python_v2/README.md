<!--
Copyright 2026 The xLLM Authors.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software distributed
under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
CONDITIONS OF ANY KIND, either express or implied.
-->

# Python v2：平台自治的执行纵向切片

本目录与旧 `xllm.python` 并存，不替换当前 C++ worker 的 Python 入口。
当前交付范围是独立执行契约、NPU DFlash/DFlash2/DSpark eager 模型与 Pipeline、proposal graph 后端，
以及 Qwen3.5 dense-text target 的 hybrid attention、GDN、权重装配和离线测试。
它不是新的完整推理服务，也没有注册 MUSA 模型。

## 框架接入开关

C++ `PyExecutorImpl` 在 `--model_impl=python_v2` 时通过
`xllm.python_v2.python_v2_executor.PythonV2Executor` 驱动本目录；
模型类与 pipeline 统一由 `xllm.python_v2.registry` 选择。
`python_v2_executor.py` 是 C++ ABI 边界，负责 opaque runtime 输入分派和 legacy 输出转换；
v2 执行核心不反向 import 旧 `xllm.python` 执行路径。

## 职责与目录

```text
ModelExecutor
  -> ExecutionPipeline
       -> Runner
            -> platform eager / graph backend
                 -> nn.Module.forward(input_ids, positions, input_embedding=None)
```

- `model_executor/`：输入/阶段输出、执行上下文、metadata builder 协议、Runner 和 Pipeline。
- `runtime.py` / `registry.py`：显式的平台装载及模型注册，不自动探测其他平台。
- `platforms/npu/`：固定为 `models`、`ops`、`pipelines`、`runners`、`execution_metadatas` 五个目录。
  - `models`：模型组图、模型专属 MLP、配置和权重加载。
  - `ops`：attention、linear、embedding、normalization、rotary、activation、cache、采样和通信算子。
  - `pipelines`：模型执行阶段的数据流与业务编排。
  - `runners`：通用 eager/graph 执行后端、graph entry/task 注册和 replay 生命周期。
  - `execution_metadatas`：各执行模块的 metadata 类型及其 builder；类型按执行语义命名，不绑定模型或投机算法。

不单独建立 layers 层；模型直接组合算子。模型中的 decoder layer 仍是模型组图的一部分，
不是一个平台公共 layers 包。NPU 根目录的 runtime 只负责平台装载和注册。

公共层没有 models、layers、ops 或跨平台业务 pipeline。平台实现不 import `xllm.python`。
该约束由 `tests/python_v2/test_qwen3_5_target.py` 的静态检查持续验证。
`RunnerBackendFactory` 在 Runner 构造时关联后端，同一阶段的后端引用同一个模型。
Registry 登记 `PipelineRegistration`，其中声明一个或多个模型资源、模型 metadata builders、
Pipeline metadata builders、backend factory 和 pipeline factory。
Executor 是唯一 composition root，先构建 Pipeline 所需资源，再统一交给 pipeline factory。
模型不再实现 `create_execution_pipeline()`，也不 import 具体 Pipeline。
Pipeline 显式注册所有 Runner；基类不接收主模型，也不隐式创建 `entry_runner`。
具体算法 Pipeline 接收已经构造好的 stage，而不是完整模型对象。
DFlash 的 decoder/proposal、DFlash2 和其他算法各自命名阶段角色，Runner 本身地位和执行机制相同。
单阶段模型由 `SingleModelExecutionPipeline` 承载，是具体 Pipeline 的特例而非基类前提。
Pipeline 决定阶段和数据流，不决定本轮 graph/eager；capture/replay 失败不重新执行 eager。

`InputBatch` 保存上游请求数、scheduled/computed counts、query boundaries 等权威信息。
`num_tokens_after_padding` 只表示容量；不得通过填充形状反推真实请求数。
`ModelInput` 的参数张量与 batch 指向相同对象，阶段间 logits 使用 `input_embedding`，不冒充 token IDs。
metadata 实现 `validate_for_batch()` 时，`ModelInput` 在构造阶段统一校验请求事实与 `InputBatch`
的通用对齐关系；attention/GDN builder 只保留 cache、page 和 phase 等模块语义校验。

Builder 在 eager 调用 `build`，在 graph entry 创建时调用 `allocate_persistent`，
并在 capture/replay 前调用 `update_persistent`。模型只按类型读取 context，不查询图执行模式。
`ModelExecutor.bind_kv_caches()` 是 KV cache 的统一装配入口：单模型直接传按 layer 排列的 cache，
多模型 pipeline 使用 model resource name 到 cache 序列的映射；所有 cache-aware builder
通过统一 `bind_kv_caches()` 接口自行选择并校验所属层。
`ModelExecutor.warmup()` 只建立传入输入对应的 graph entry，不执行 replay；可以一次传入多个
`ModelInput`，由 Pipeline 依次建立各阶段 entry。`RunnerConfig.graph_capture_sizes` 按 token 行数声明要覆盖的 bucket；
非空时 warmup 结束后会校验所有 bucket 都已 capture，未覆盖会直接报错。每个 Runner 使用启动期固定的
`query_width`，DFlash/DFlash2 的 decoder 与 proposal 由 Pipeline 分别注入自己的宽度，不在 replay 时从
请求粒度反推。`reset_graphs()` 释放 graph entry、update stream/event 和 entry-scoped 资源。
Execute 不再隐式 capture：未命中 warmup entry 时回退 eager；已进入 graph replay 后失败则直接报错，不回退 eager。
ForwardContext 使用 ContextVar 隔离嵌套调用和不同线程，退出或异常时恢复上一层 context。

## NPU DFlash

`qwen3_dflash` 通过 `DFlashModelForCausalLM` 向 DFlash Pipeline 暴露 backbone 和 logits 计算；
DFlash decoder stage 在一次调用中执行 source backbone 和 proposal 行的 LM head，
返回 `(logits, hidden)`；不计算 anchor logits。独立 proposal 阶段产生 `ModelOutput.draft_proposal`。
无采样请求只运行 decoder，不执行 proposal Runner；各 Runner 独立决定本次 eager/graph，不进行跨 rank 图准入投票。
仅无约束 greedy proposal 可入图。有 penalty/filter 时独立回退 eager，
调用 native `xllm_runtime.sampling_parameters_to` / `sample_logits`，保留原采样参数。
随机 draft sampling 和 draft probabilities 在 decoder 执行前拒绝。

`models/qwen3.py` 只包含纯 Qwen3 模型语义：网络、自己的 forward 和主干权重初始化。
`models/speculative/dflash.py` 持有与 backbone 无关的 `DFlashContextProjection`、`DFlashModel`
资源组合和 compute contract；`models/speculative/qwen3_dflash.py` 只负责 Qwen3 配置、backbone、权重装配，
以及对上暴露 `PyModelBase` 接口的 `DFlashQwen3ForCausalLM` facade。
DFlash-specific config、context projection 和 LM-head 相关组合不放入纯 Qwen3 文件。
`pipelines/dflash_pipeline.py` 同时包含模型无关的 `DFlashModelForCausalLM` 契约、
decoder/proposal stage、Pipeline 和通用 factory；文件不 import Qwen3 或任何具体模型。
具体模型只实现 source 契约。`DFlashExecutionPipeline` 只接收 stage，不接收完整模型。

DFlash draft 变体的初始化调用 `Qwen3Model.load_weights()` 装配 Qwen3 主干，
然后只初始化自己的 FC、hidden norm、embedding/LM head 等补充组件；不再复制逐层 QKV/MLP/TP 加载代码。
这不是恢复通用权重装配框架，而是调用同一个真实基座已经实现的初始化能力。

构造时可以传入 `state_dicts`（Tensor mapping 或已有的 native StateDict）：

```python
model = DFlashQwen3ForCausalLM(config, state_dicts=[checkpoint_tensors])
```

包装层把权重交给真实模型，由真实模型的构造阶段完成装配。
仅提供配置时，仍可先构造再交付权重，以兼容现有 C++ ABI 的分阶段初始化时序；包装入口只转发调用。
加载按模型自己的 TP 配置执行，显式传入的 rank/size 若与配置冲突则拒绝。

Qwen3 基座只加载构造时由它负责创建的 embedding；DFlash 借用的词表模块由 draft 组件处理，
后续重新装配主干时不会误要求 checkpoint 中存在借用的 embedding，也不会覆盖它。
词表读取使用 `get_lm_head()` / `get_token_embedding()`，包装层不另存 LM head。
backbone forward 仍只返回 hidden，stage 决定是否组合 logits/selector；参数归属不固定执行组合。
权重材料化写入模型自身存储，reference-basis 适配不会修改调用方提供的 checkpoint Tensor。
多卡运行前，调用方须通过 NPU `ops.distributed.communication.register_group` 显式注册 TP/DP 组。

本切片使用 NPU 自有的 `[pages, page_size, local_kv_heads, head_dim]` cache 布局。
调用方在 `PlannedPagedAttentionMetadataBuilder` 上绑定每层 K/V，再提供 request-major block table、
包含整个 query block 的 KV lengths 和 token-major slot mapping。
Builder 验证这些事实一致，并在 eager 前一次性准备 host plan；模型层不做每层 D2H 或 plan 准备。
该 attention eager 路径直接走 FIA；NPU windowed 路径使用 block-window gather + FIA，并支持固定 query block 的 ACL Graph replay。

## NPU 算子性能对齐

v2 热路径在 NPU 上直接复用旧 Python 路径使用的原生算子：`silu_and_mul`、fused RMSNorm、
Split-QKV/RMSNorm/RoPE Triton kernel、Fractal-NZ row-parallel matmul、paged-cache 写入和 FIA attention。
DFlash/DFlash2/DSpark 的 proposal attention 使用 FIA；target full attention 与 GDN 也分别使用 FIA 和
Mega-GDN 原生算子。DFlash2 block convolution 与 candidate selector 与旧 Python 实现保持同一算子图
（matmul、top-k、embedding、einsum）；仓库当前没有这两个组件的 NPU AscendC fused kernel。

DFlash-family decoder 已使用持久 block table、KV lengths 和 slot mapping 入图。windowed layer 使用固定窗口
gather；full-attention layer 使用 FIA `.out`、workspace 和 ACL graph task。replay 由独立 update stream
更新 host-side FIA 参数，并通过 `ExternalEvent` 与 compute stream 同步。真实性能对齐仍需在目标 NPU 上
比较 old/new 同模型端到端指标。full-attention graph 要求上游直接提供 host KV lengths，replay 路径
禁止对 `kv_seq_lens` 做临时 D2H `tolist()`。
FIA 的 eager kernel 与 ACL graph adapter 共享同一算子入口，但资源所有权分层明确：
`runners/acl_graph.py` 提供通用的 graph entry/task 注册与 replay 生命周期，
`ops/attention/fia.py` 负责 FIA 专属的 workspace、output/LSE 和 task-update 构造。
新增 FIA 图资源时必须通过前者登记，不能另建一套 capture/replay 路径。
固定窗口的 positions、physical slots、valid mask 和 visibility mask 均由 metadata builder 生成，
作为 `PagedAttentionPlan` 放入 metadata；attention forward 只消费 plan 并调用 FIA。

## 验证与未覆盖范围

```bash
python -m pytest -q tests/python_v2 tests/scripts/test_wheel_metadata.py
ruff check setup.py xllm/python_v2 tests/python_v2 tests/scripts/test_wheel_metadata.py
ruff format --check setup.py xllm/python_v2 tests/python_v2 tests/scripts/test_wheel_metadata.py
```

CPU 离线测试包括：真实单层模型与独立 dense reference 的数值对齐、context KV 写入和 checkpoint 加载，
以及 decoder-only、proposal、采样回退、warmup、Runner 本地图准入、metadata 地址/padding 和失败传播。
模型初始化回归还覆盖 TP2 下 Q 头切分与 K/V 头复制、可选词表权重，以及 QuaRot 填补缺失词表时的 checkpoint 不变性。
graph 测试显式注入 CPU lifecycle double，不能作为真实 NPU capture/replay 的证据。
测试沿用现有 DFlash/DFlash2/DSpark 回归场景；旧测试保留不动。
新契约测试集中覆盖 context 隔离、持久资源生命周期和有副作用后的失败传播。

Qwen3.5 paged target decoder 的 decode/spec-verify 已接入持久化 metadata 与 ACL Graph；
prefill 仍走 eager。DFlash-family draft decoder 和 proposal 均可独立入图。
真实 NPU 上的 windowed/full-attention draft graph smoke 已验证；TP/DP collectives、完整模型误差、性能和真实权重服务尚未验证。
C++ worker bootstrap、原生 KV cache 布局、设备侧 pending-query/prelaunch 和 worker 输出适配尚未接入 v2。

`setup.py` 的 wheel staging 会复制公共契约和 `--device` 对应的平台实现，排除其他平台和 bytecode。
没有对应平台 runtime 的产物不会携带不可用的 v2 包，并清理上一次 staging 的旧平台文件。
离线 staging 测试不等于完整 native wheel 编译。

后续先补 worker 接线，再做 Qwen3.5 target graph 的显式设备验证。

## NPU Qwen3.5 dense-text target

`qwen3_5_text` 注册一个 target 模型资源和 attention/GDN metadata builders；
target worker 始终构建单模型 Pipeline。投机解码由 runtime 的 speculative worker 使用独立的
target/draft ModelExecutor 组合，模型本地 Pipeline 不需要在请求执行时切换算法。
模型文件自身负责 `model.language_model.*` checkpoint 名称、QKV/gate-up 融合、TP 切分、GDN 原生
Conv/SSM 参数布局、LM head 和 BF16 NPU NZ 权重准备，不依赖旧模型加载公共框架。

`ops/attention/fia.py` 统一承接 full、causal sliding 和 block-window 语义，并直接衔接
`xllm_ops.reshape_paged_cache` 与 NPU FIA paged attention；
`ops/attention/gdn.py` 直接衔接 `mega_gdn_prefill`、`mega_gdn_decode` 和 `mega_gdn_mtp_decode`。
prefill/decode/spec-verify 的 typed metadata 与 builder 统一位于 `execution_metadatas/`。
Normalization、rotary、linear 和 cache
算子分别归入对应的 `ops` 通用模块，不转调旧 `xllm.python.kernels`，也不在 `ops` 下建立模型前缀目录或文件。

当前 target 只覆盖 dense text，不包含 Qwen3.5 MoE、VLM、MTP draft 或 sequence parallel。
Qwen3.5 paged attention target graph metadata 已接管 decode/spec-verify 的 block table、slot mapping
和 sequence lengths；builder 显式拒绝 prefill graph，prefill 继续执行 eager 路径。

DFlash draft 在 python_v2 中同时注册 `qwen3_dflash`、`DFlashDraftModel` 和
`DFlashQwen3Model`，由 `DFlashExecutionPipeline` 执行 draft decoder/proposal 阶段。
Qwen3.5 target 在 `num_speculative_tokens > 0` 时仍构建单模型 target Pipeline，
由 speculative worker 与 DFlash draft Pipeline 组合完成 proposal、validate 和状态提交。

DFlash2 draft 注册 `qwen3_dflash2`、`DFlash2DraftModel` 和 `DFlash2Qwen3Model`。
模型在 DFlash backbone 上增加 per-layer block convolution 和 candidate selector；
decoder stage 返回 proposal hidden、top-k candidate ids 和 edge logits，
proposal stage 根据 selector edge 与请求级采样参数选择一条完整候选路径。
selector 仅对无温度缩放的 greedy 请求启用 ACL Graph，随机、混合采样和 temperature 回退 eager。

DSpark draft 注册 `qwen3_dspark`、`DSparkDraftModel` 和 `Qwen3DSparkModel`。
`models/speculative/dspark.py` 维护与 backbone 无关的 Markov/confidence heads、词表映射和 `DSparkModel`
资源契约；`models/speculative/qwen3_dspark.py` 负责 Qwen3 backbone、权重装配和 `PyModelBase` facade。
`DSparkExecutionPipeline` 的 decoder stage 产出 draft logits 与 hidden，
proposal stage 使用 Markov head 逐步修正 logits 并生成 draft tokens，
confidence head 可选返回每一步置信度。DSpark 的 pipeline metadata（proposal hidden 和采样）
在注册项中显式声明，模型 metadata 仅包含 DFlash 风格 target attention。
当前 python_v2 DSpark 只支持 full-attention draft；sliding-window DSpark 尚未迁移。
