# AllSpark ABS 专项测试

对应 [test-allspark-abs.cpp](test-allspark-abs.cpp)，目标为 `test-allspark-abs`。实现规则见[适配设计](../../docs/ggml-allspark-div-abs-clamp.md)。

## 组图与比较

分别调用 `ggml_abs` 和 `ggml_abs_inplace`。核对节点为 `GGML_OP_UNARY` 且 `ggml_get_unary_op()` 为 `GGML_UNARY_OP_ABS`。对 F32、F16、BF16 分别运行。要求能力查询和执行一致，实际提交 AbsOp。输出保持输入的类型与形状。

输入按目标 dtype 编码后在两侧使用同一份数据。以 ggml CPU 为参考，同位置 NaN 和匹配的正无穷先逐项检查，再对有限元素使用 ggml 官方 `nmse(AllSpark, CPU, n) <= 1e-7`。正负零输入都应得到正零，额外检查 signbit。全零及全特殊值按总设计单独判定。

## 用例矩阵

| 编号 | 输入或布局 | 预期 |
|---|---|---|
| A01 | [17,3]、[5,7,11,13]，包含正负小数 | 有限值与 CPU 对照，覆盖尾部元素 |
| A02 | [-3.5,+3.5,-0,+0,-Inf,+Inf,NaN] | [3.5,3.5,+0,+0,+Inf,+Inf,NaN] |
| A03 | 仅含 NaN 和 ±Inf，另设一组全为 ±0 | 逐项检查，不让无效 NMSE 决定结果 |
| A04 | 各 dtype 最大有限值、最小正常值、正负次正规数 | 检查特殊值分类。独立记录有限值平方溢出或下溢，禁止 NaN 误差静默通过 |
| A05 | 行连续、外层带间隔且 offset 非零的 view，输出连续 | 只读取逻辑元素，正确处理 stride 和 offset |
| A06 | 连续原地、部分重叠、非连续原地 view | 用输入快照生成预期。确认 padding 和保护区未变化，未支持的回写布局须在能力查询时拒绝 |
| A07 | 非 ABS 子操作、非浮点类型、非法输出布局 | 本次 ABS 分支不得误接其他 UNARY，非法元数据须拒绝 |
| A08 | 空节点 | 图执行跳过，不向 ACLIB 提交空 AbsOp |

比较器负例包含预期 NaN 却得到有限数、负无穷未转正、负零未转正，以及 NaN 匹配但普通有限元素错误的情况。
