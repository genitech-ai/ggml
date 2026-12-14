# AllSpark 的 DIV、ABS 和 CLAMP 适配设计

适用基线为 ggml `564c5d16`、AllSpark GX815P 和配套 ACLIB。文末记录独立 SDK 探针和 ggml 后端集成验证范围。

## 1. 设计结论

| ggml 节点 | ACLIB 实现 | 选择依据 | 专项测试 |
|---|---|---|---|
| `GGML_OP_DIV` | `DivTrueOp` 或 `DivOp` | 同一节点根据类型、布局、广播和实际存储关系选路 | [DIV](../tests/allspark-tests/test-allspark-div.md) |
| `GGML_OP_UNARY` + `GGML_UNARY_OP_ABS` | `AbsOp` | 按 `ggml_get_unary_op()` 识别 ABS | [ABS](../tests/allspark-tests/test-allspark-abs.md) |
| `GGML_OP_CLAMP` | `ClampOp` | 独立操作码，复用一元布局准备，保留 ACLIB 特殊值 | [CLAMP](../tests/allspark-tests/test-allspark-clamp.md) |

三项都覆盖 F32、F16、BF16。有限值采用本仓库 ggml 官方 NMSE 和默认上限 `1e-7`。NaN、Inf 和指定的零符号按位置检查。CLAMP 的特殊值以 ACLIB 契约为准，普通有限值继续与 ggml CPU 对照。

## 2. DIV 的两条执行路径

[ggml_div_impl](../src/ggml.c#L2306) 固定输入顺序为被除数 a、除数 b。输出类型和形状沿用 a，要求 `ggml_can_repeat(b, a)`。普通和原地 API 都生成 `GGML_OP_DIV`。与 [ADD 选择 AddOp 或 AddOp_](../src/ggml-allspark/allspark_ops.cpp) 相同，ggml 只保留一个操作码，由后端选择 SDK 接口。两个除法接口都做真除法，`DivTrueOp` 没有原地专用语义。

### 2.1 选择规则

先执行公共校验，再按下表从上到下匹配。类型以 `a / b → dst` 表示。

| 场景 | 接口 | 约束与处理 |
|---|---|---|
| 三者同为 F32、F16 或 BF16，连续、同形或普通单例广播，输出与输入分离 | `DivTrueOp` | 准备后的描述符 rank 为 1–8，逐维相等或为 1，广播结果等于 dst，公共类型等于 dst |
| 有合法非连续步长，或 ggml 非单例周期重复 | `DivOp` | 复用 binary plan，保留元素步长。首版将需要拆轴的周期重复统一交给此路径 |
| F16 / F32 → F16，BF16 / F32 → BF16 | `DivOp` | 保持除数精度，允许公共 F32 结果写回 a 的类型。BF16 写回已在当前 GX815P SIM 样例验证，发布制品需复测 |
| dst 与任一输入同址或部分重叠 | `DivOp` | 同时检查类型及布局可由 Div 表达。首版复用现有临时输出与回写逻辑，按原始存储关系选路，避免临时地址掩盖重叠 |
| 非法重复、输出内部重叠、跨度溢出、输出与 a 不同形或不同类型、上述范围外的类型 | 拒绝 | 能力查询返回 false，不向 ACLIB 提交 |

连续的单元素除数按 rank 至少为 1 的 Tensor 处理。若实际描述符为 rank 0，不能走 DivTrue。ggml 单维从 2 重复到 6 应得到 `[b0,b1,b0,b1,b0,b1]`，拆为外层重复 3 次、内层长度 2，b 在外层广播。保留 [CPU 二元计算](../src/ggml-cpu/binary-ops.cpp) 的除数顺序和逐维取模语义，禁止给除数加 epsilon。

### 2.2 调用与生命周期

- 在 [op_tensor.cpp](../src/ggml-allspark/op_tensor.cpp) 的 `ggml_allspark_prepare_binary()` 复用形状、步长、跨度和广播拆轴计算。为 DIV 增加类型白名单与输出内部重叠校验。采用 [CUDA 的二元广播复用方式](../src/ggml-cuda/binbcast.cu#L466) 和 [CANN 的统一二元入口](../src/ggml-cann/ggml-cann.cpp#L1807)。
- 在 `ggml_allspark_binary_op` 处理重叠之前，根据计划和原始输入输出地址确定执行路径，将选择结果传到 `ggml_allspark_div`。能力查询时地址可能尚未分配，此时只检查元数据并确保存在可执行路径。实际提交前再次校验存储、对齐、设备归属和重叠。
- DivTrue 使用 `Tensors_ptr{a, b}`、`Tensors_ptr{dst}`、`DivTrueAttrs{}`。Div 使用 `MixedInputs{{a, b}, {}}`、`Tensors_ptr{dst}`、`DivAttrs{std::nullopt}`。标量列表为空，禁止传空字符串、floor 或 trunc。
- 保持两个算子及其输入、输出、MixedInputs 的生命周期到对应 stream 完成。调用共同的 `ggml_allspark_submit_aclib()` 查询 workspace，当前两个接口均为 0。选择在提交之前完成。提交报错后向上报告，避免已入队任务再次写入结果。

## 3. ABS 与 CLAMP

### 3.1 一元布局与执行

参考 [ggml_unary_impl](../src/ggml.c#L6150)、[CUDA ABS](../src/ggml-cuda/unary.cu#L217) 和 [CANN 的 UNARY 子分派](../src/ggml-cann/ggml-cann.cpp#L1810)。`ggml_allspark_unary_plan` 保存公共 dtype、元素大小、两个布局及原始访问跨度。ABS 和 CLAMP 共用 `ggml_allspark_prepare_unary` 校验元数据，在 `ggml_allspark_unary_op` 模板内绑定描述符并提交。

- 校验输入输出同形同类型、合法跨度、步长可整除元素大小、无内部重叠。按 ggml 维度反序构造 ACLIB 描述符，地址已经包含 view 偏移，描述符 offset 为 0。
- 支持连续输入及行连续、外层有间隔的输入。ACLIB 输出绑定连续 Tensor。空节点沿用后端图执行的跳过逻辑，不向 AbsOp 传空 Tensor。
- 连续独立输出直接写入。原地或部分重叠时，使用同流临时连续输出后回写。行内连续、行间带间隔的原地输出逐行按目标步长回写，保留 padding。行内步长与元素大小不同的布局在能力查询时拒绝。
- 复用内存池、workspace 查询、异步提交以及失败时的延迟归池机制。布局整理所需内存与算子 workspace 分别统计。

### 3.2 ABS

仅当 `ggml_get_unary_op(dst) == GGML_UNARY_OP_ABS` 时接入 `AbsOp`，属性为 `AbsAttrs{}`。其他 UNARY 子操作保持原有能力。按 [CPU fabsf](../src/ggml-cpu/unary-ops.cpp#L3) 验证 NaN 仍为 NaN、正负无穷均为正无穷、正负零均为正零。

### 3.3 CLAMP

从 [ggml_clamp_impl](../src/ggml.c#L4167) 写入的 `op_params` 通过 `memcpy` 读出两个 float，顺序参考 [CANN CLAMP](../src/ggml-cann/aclnn_ops.cpp#L526)。分别扩展为 double 传入 `ClampAttrs{min_value, max_value}`，执行一次 `ClampOp`。首版开放有序且非 NaN 的上下界，包含相等及无穷界。NaN 界值或反向界值由能力查询拒绝。

**保留 ACLIB 输出。** 输入 NaN 传播为 NaN，正负无穷按转换到输入类型后的上下界裁剪，零符号保留 ACLIB 行为。不插入 NanToNumOp、AbsOp 或 CPU 修正，也不扫描设备输入。原地和布局所需临时内存仍按公共规则处理。

[CPU CLAMP](../src/ggml-cpu/ops.cpp#L6174) 在有序非 NaN 界值下会把 NaN 输入变为上界。AllSpark 保留 NaN，后续节点可以观察到该差异。多节点图不能只根据末端的 NaN 推断正确性，应构造包含 ACLIB CLAMP 预期输出的独立参考链，或使用单节点专项验证。其他后端和 CPU 代码保持原样。

## 4. 精度比较

### 4.1 官方 NMSE

依据 [nmse](../tests/test-backend-ops.cpp#L326)、[默认阈值](../tests/test-backend-ops.cpp#L1273)、[比较回调](../tests/test-backend-ops.cpp#L1616) 和 [后端参数顺序](../tests/test-backend-ops.cpp#L17017)。记 a 为第一个参数，即 AllSpark 输出，b 为第二个参数，即参考输出。对通过特殊值检查后成对保留的有限元素计算

```text
NMSE = sum((a[i] - b[i])²) / sum(a[i]²)
通过条件为 NMSE <= 1e-7
```

三个算子的各条路径、各 dtype 和每个用例分别判定，不能跨用例合并误差。[AllSpark 专项比较器](../tests/allspark-tests/test-allspark-compare.h) 独立实现与官方一致的公式和默认阈值，逐项使用 float 运算，以 double 累加。不得反转分母、添加 epsilon、改用逐位一致作为普通有限值门槛，或为低精度单独放宽阈值。

### 4.2 特殊值判定顺序

1. 在计算前保存逻辑输入和属性，原地用例尤其需要保存。DIV、ABS 以 CPU 结果判断应出现的特殊值。CLAMP 依据原始输入和 ACLIB 属性语义独立生成特殊值期望，详细规则见 [CLAMP 测试文档](../tests/allspark-tests/test-allspark-clamp.md)。
2. 按同一逻辑索引检查。期望 NaN 时实际必须为 NaN，无需比较 payload。期望 Inf 时实际必须是同号 Inf，有限最大值不能替代 Inf。期望有限时出现 NaN 或 Inf 立即失败。指定的零符号用例另检查 signbit。
3. 仅移除已经匹配的非有限结果对。保留所有有限结果对，包括无穷输入被 CLAMP 裁到有限边界的结果。不能按设备输出单方面丢弃元素。
4. 正常有限集合按官方 NMSE 判定。以下为比较器外围保护，不改变官方公式。全部位置均为已匹配特殊值时记录有限数为 0，跳过 NMSE。有限对全为零且两侧一致时通过。分母为零且存在差异时失败。若极值用例发生平方溢出或下溢，单列边界用例并显式报告。对于两侧完全相同的有限向量可直接记零误差，其余无效指标判失败，禁止凭 `NaN > threshold` 为假判通过。
5. 上述规则只用于 `tests/allspark-tests/` 下的 DIV、ABS、CLAMP 专项测试。官方 `tests/test-backend-ops.cpp` 保持原样，通用比较仍将任一侧出现 NaN 判为失败。CLAMP 的 NaN 传播由专项测试验证。

每份专项测试覆盖一个反例，例如同一位置 NaN 已匹配，但另一个普通值错误，整体必须失败。日志至少给出算子、SDK 路径、dtype、布局、有限元素数、NMSE、阈值和首个不匹配位置。

## 5. 实现文件

| 文件 | 实现内容 |
|---|---|
| [src/ggml-allspark/common.h](../src/ggml-allspark/common.h) | inflight 增加 DivTrueOp、DivOp、AbsOp、ClampOp，持有 Div 所需 MixedInputs |
| [src/ggml-allspark/op_tensor.h](../src/ggml-allspark/op_tensor.h) | 增加一元计划和 DIV 路径选择所需的布局信息 |
| [src/ggml-allspark/op_tensor.cpp](../src/ggml-allspark/op_tensor.cpp) | 共享形状、步长、类型和输出重叠检查，准备一元布局，识别广播与周期重复 |
| [src/ggml-allspark/allspark_ops.h](../src/ggml-allspark/allspark_ops.h) | 三个 ggml 算子声明、临时输出前的 DIV 选路 |
| [src/ggml-allspark/allspark_ops.cpp](../src/ggml-allspark/allspark_ops.cpp) | 两种 DIV 构造方式、ABS 和 CLAMP 单算子提交、一元执行模板及必要的布局回写 |
| [src/ggml-allspark/ggml-allspark.cpp](../src/ggml-allspark/ggml-allspark.cpp) | 同步扩展 supports_op 和 compute_forward，UNARY 仅接入 ABS |
| [src/ggml-allspark/CMakeLists.txt](../src/ggml-allspark/CMakeLists.txt) | 检查四个 SDK 类的构造、workspace 和异步执行符号 |
| [tests/allspark-tests/CMakeLists.txt](../tests/allspark-tests/CMakeLists.txt) | 为验证真实分派的专项测试配置内部及 SDK 头文件 |
| [tests/allspark-tests/test-allspark-backend.cpp](../tests/allspark-tests/test-allspark-backend.cpp) | 用仍未接入的 SQR 保留不支持操作的错误路径测试 |
| [tests/allspark-tests/test-allspark-elementwise.h](../tests/allspark-tests/test-allspark-elementwise.h) | 共享 CPU 图复制、输入快照、分派断言和输出保护区检查 |
| [tests/allspark-tests/test-allspark-compare.h](../tests/allspark-tests/test-allspark-compare.h) | 按 ggml 官方公式和阈值计算 NMSE，检查特殊值，按 ACLIB 语义生成 CLAMP 特殊值期望 |
| [tests/allspark-tests/test-allspark-div.cpp](../tests/allspark-tests/test-allspark-div.cpp) | 同一专项覆盖 DivTrue 和 Div，断言选路以及数值 |
| [tests/allspark-tests/test-allspark-abs.cpp](../tests/allspark-tests/test-allspark-abs.cpp) | 独立覆盖 ABS 子分派和数值 |
| [tests/allspark-tests/test-allspark-clamp.cpp](../tests/allspark-tests/test-allspark-clamp.cpp) | 独立覆盖 ACLIB 特殊值、界值舍入和普通输入 |

[专项 CMake](../tests/allspark-tests/CMakeLists.txt) 和 [CI runner](../ci/allspark_ci/runner.py#L58) 自动发现 cpp 文件。三个 Markdown 测试文档不会注册为可执行目标。无需修改 ggml 公共 API、CPU、CUDA、CANN 或 CI 发现逻辑。

## 6. 证据与验收范围

- 使用本地 GX815P x86 SIM，ACLIB 包 SHA256 前缀 `1e5478716fbdc516`，CPU 参考库来自 `564c5d16`。独立探针调用 SDK、同步并回读结果。
- DivTrue 同形特殊值、DivTrue 单例广播、Div 非连续除数各覆盖 F32、F16、BF16，合计 9 组。各组有限值 NMSE 为 0，特殊值不匹配数为 0。另有 Div 混合写回和周期重复样例，不能据此推断所有形状或真机性能。
- ABS 的 NaN、Inf 和零样例符合预期。对 `[-0.3, 0.7]`，三种类型的原生 ClampOp 均传播 NaN。对 `[0, 1]`，输入负零时观察到负零输出。该行为按本次需求保留。
- GX815P SIM 后端集成验证覆盖 8 个 AllSpark 测试程序。DIV、ABS、CLAMP 专项分别覆盖 35、30、48 组数值用例，提交后在同步前核对实际 ACLIB 类型。其中 DivOp 实际执行 26 次，DivTrueOp 执行 9 次。
- 最终构建按用例分批运行 `test-backend-ops`，GX815P SIM 和关闭 AllSpark 的 CPU 构建均为 188/188 通过。两侧逐项核对用例名和次数，包含 DIV 148 组、ABS 28 组、CLAMP 12 组。
- Infer、ASIC 真机数值和设备 trace 仍待验证。模拟器通过不代表真机验收。

## 7. 本地复测

在已配置匹配 GX815P SDK 的构建环境中，修改源码后重新运行 CMake 配置以发现新增目标。以下命令假设构建目录为 `build`，且已初始化 Runtime、ACLIB 和模拟器库路径。

```bash
cmake --build build --target test-allspark-div test-allspark-abs test-allspark-clamp test-backend-ops
build/bin/test-allspark-div
build/bin/test-allspark-abs
build/bin/test-allspark-clamp
build/bin/test-backend-ops test -b allspark:0 -o DIV,ABS,CLAMP
```
