---
title: "Rerank 整组调度"
---

`/v1/rerank` 将同一 HTTP 请求展开的所有 item 作为一个调度组提交。
Qwen3 reranker 的每个 query/document pair 是一个 item；embedding rerank 的
所有 document 和 query embedding 属于同一个组。普通 completion、chat 和
embedding 接口继续使用原有单请求调度入口。

## 调度契约

预处理全部成功后才发布整个组。调度器先执行原有普通请求策略，再检查剩余
sequence/token 预算是否容纳整个组；符合原有 mixed-batch 模式时可以追加到
已有 batch，否则等待后续 step。入队时按每个 item 的完整 prompt token 数
预检单步容量；调度前的初步预算检查也在缓存匹配之前。KV 分配成功并匹配
prefix cache 后，写入 batch 的预算按剩余待计算 token 数扣减，不对单个
item 做 chunked-prefill 切片。所有 KV 分配成功后才能提交任何成员；部分
分配失败会释放本次分配，保留整组等待重试。

单组 item 数、完整 prompt token 总量或 KV 需求超过引擎单 step 上限时，
返回参数错误，不拆组。队列已满时返回资源不足。排队中的组如有成员取消或
断开连接，整组失败；排队超过 30 秒也整组失败。因此同 step 保证不等于
高负载下无排队或延时上限保证。响应收齐所有成员后统一排序返回，任一成员
失败不会生成部分成功结果。

## 当前支持范围

当前支持 ContinuousScheduler 的非 PD、关闭 schedule overlap、DP=CP=1、
无推测解码、无 linear-attention 模型。Qwen3 reranker 启动时要求 DP=CP=1，
并将 PD 分离、schedule overlap 和推测解码配置归一化为关闭状态。
Qwen3 reranker 还支持 Native
AGGREGATED 的 service-routing 注册和完整 HTTP 评分响应。成员必须为单
sequence、非流式、无 beam-search、最多生成一个 token。不兼容模式
明确返回不支持，不能静默退回逐 item 调度。整组在同一个 DP rank 上调度。
开启 prefix cache 时，KV 分配会尝试复用已有前缀；组路径不主动发起存储预取。
普通请求路径不变。

Qwen3 模型使用 `--enable_qwen3_reranker=true`，接口按照模型卡构造完整的
instruct/query/document 提示词，并返回 yes/no 二分类归一化的 yes 概率。
例如：

```sh
xllm --model=/path/to/Qwen3-Reranker-4B --backend=llm --model_impl=native \
  --enable_qwen3_reranker=true --enable_disagg_pd=false \
  --enable_service_routing=false --enable_schedule_overlap=false \
  --dp_size=1 --cp_size=1 --enable_graph=false \
  --max_seqs_per_batch=8 --max_tokens_per_batch=4096
```

## 验证

日志 `rerank_group_member` 含 `group_id`、`step_id`、`item_index` 和
`compute_tokens`，表示该 item 在 KV 分配和 prefix cache 匹配后仍需计算的
token 数；同组的所有 item 必须具有相同 step_id。
`rerank_group_scheduled` 汇总提交成员数和 `compute_tokens`，后者是各成员
待计算 token 数之和，不是完整 prompt token 总量。step_id 是调度器本地
调度轮次编号，空轮次也递增，不是跨实例全局执行编号。
`rerank_group` 队列指标按等待中的成员数统计。

已有 `scheduler_test` 中的 `ContinuousSchedulerRerankTest` 覆盖整组完整
prompt 批处理及普通请求 chunk 预算、超预算拒绝、部分 KV 分配失败回滚。


2026-11-26 联动验证：已支持非PD Native AGGREGATED的service-routing注册与
整组HTTP评分响应。V2 correlation和有序routing_prompt_token_ids单独携带，
不作为pair inference tokens。内部item不推送Generations，统一由原HTTP调用
收齐评分。四实例4×128真实测试详情见Service开发分支的
`docs/design/implementation/RERANK_V2_VALIDATION_20261126.md`。
有序逻辑prompt的真实cache-aware索引仍待实现，本轮关闭prefix cache。
