# AllSpark ADD 输出写入设计

GGML 保留一个非量化 `GGML_OP_ADD` 入口，由 AllSpark 在执行时根据设备地址和布局选择 ACLIB 算子。独立输出使用 `AddOp`。输出精确覆盖第一个输入时，使用显式 `AddOp_` 更新该输入。两条路径都直接写入 GGML 的 `dst`。适配层可识别的非法布局或不支持的地址关系在提交前报错。ACLIB 自身也可能在算子构造、workspace 准备、提交或同步时报告错误。

## 1. 调度与 dtype 约定

AllSpark 的设备能力查询保持如下形式，与 CANN 一致。

```cpp
case GGML_OP_ADD:
    return true;
```

本期支持范围是 `F32 + F32 → F32`、`F16 + F16 → F16` 和 `BF16 + BF16 → BF16`。只用注释说明这一范围。调度和 ADD 执行均不增加输入或输出 dtype 组合判断。创建 ACLIB 描述符时仍分别映射三个张量各自的真实 dtype，尤其不能把 `src0->type` 当作 `dst->type` 填入。上述约定描述输入和输出的存储类型，累加精度由算子实现决定。

建议放在 AllSpark ADD 接口说明中的注释为

```cpp
/**
 * @brief Adds two tensors and writes the result directly to dst.
 *
 * Supported inputs and output all have the same type: F32, F16, or BF16.
 * Mixed-type ADD is currently unsupported.
 */
```

`return true` 表示调度器可以选择 AllSpark 执行 ADD。调用方构造混合 dtype 节点时，调度器仍可能选中 AllSpark。即使某个 SDK 接受其中一种组合，也不将其列为本期支持能力。设计不引入 host Cast、设备 Cast 或基于 dtype 的 CPU 回退。

## 2. 输出写在哪里

普通 ADD 的输出由 GGML 分配。分配器可将最后一次使用、布局相同的输入缓冲复用给输出。`ggml_add_inplace(ctx, a, b)` 将结果构造成 `a` 的 view。两种方式都可能让 `src0` 与 `dst` 指向同一设备地址。CANN 的 GGML ADD 总是传有效的输出描述符，因此即使同址也会调用 `aclnnAdd`。AllSpark 采用相同的真实地址绑定方式，并为原地更新显式选择 `AddOp_`。[GGML 建图](../src/ggml.c) · [CANN 二元算子入口](../src/ggml-cann/aclnn_ops.h) · [CANN 的 aclnn_add](../src/ggml-cann/aclnn_ops.cpp)

在已约定同 dtype 的前提下，精确覆盖要求设备地址、形状和字节 stride 都一致，可用 `data`、`ggml_are_same_shape` 和 `ggml_are_same_stride` 判断。检查发生在设备存储校验之后、构造 ACLIB 算子之前。此时也能看到分配器的地址复用结果。检测两个张量的存储跨度是否相交时，可复用已有的 `ggml_allspark_ranges_overlap`。跨度包含 stride 留出的间隙，因此可能保守地将两组实际互不相交的元素判为重叠。[GGML 缓冲复用](../src/ggml-alloc.c) · [AllSpark 地址范围比较](../src/ggml-allspark/common.h)

图执行入口会跳过空输出节点。下列规则适用于有计算标记的非空 ADD。空输出无需设备地址、广播拆轴或 ACLIB 提交。[AllSpark 图执行入口](../src/ggml-allspark/ggml-allspark.cpp)

### 分派顺序

1. 如果 `dst` 与两个输入的存储跨度都分离，调用 `AddOp`，输出描述符绑定 `dst->data`。
2. 如果 `dst` 精确覆盖 `src0` 且与 `src1` 分离，在该 SDK 版本已验证的原地布局范围内调用 `AddOp_`。输入列表仍为 `[src0, src1]`，输出列表为 `[dst]`。第一个输入和输出描述符指向同一地址及布局。
3. 对其余重叠关系、构建时缺少原地入口、或已知超出原地布局范围的请求，在提交该 ADD 前报错。对于已选路径，ACLIB 实际返回的错误按发生阶段上报。

| 提交时的存储关系 | ACLIB 调用 | 条件和边界 |
| --- | --- | --- |
| `dst` 独立于两个输入 | `AddOp` | 两个输入描述符绑定源地址，输出描述符绑定真实 `dst` 及其 stride。 |
| `dst` 精确覆盖 `src0`，且与 `src1` 分离 | `AddOp_`，执行 `src0 += src1` | 目标 SDK 须支持本次布局和右输入的读取方式。 |
| `dst` 只精确覆盖 `src1` | 本期提交前报告不支持 | 后续可单独验证交换输入的 `AddOp_`。同 dtype、同形、`alpha = 1` 且另一输入独立时，可表示成 `src1 += src0`。 |
| `dst` 部分覆盖输入、同首地址不同布局，或两个输入均与输出重叠 | 缺少已确认的直接写入路径时，提交前报告不支持 | `AddOp_` 更新其第一个输入，不负责保存另一个输入的旧值。例如输出首元素覆盖广播标量，后续元素仍然需要原标量。三者完全同址的 `x += x` 也应单独验证。 |
| 仅构建了普通 ADD，或精确原地布局超出已确认范围 | 原地请求报告不支持 | 由构建时探测和已验证的布局条件决定。普通 ADD 仍可用于独立输出。 |

**可沿用的原地能力。** 基线 `15122b9f` 只在 F32、三者连续、两个输入同形、输出精确覆盖 `src0` 且 `src1` 与输出分离时走 `AddOp_`，并把三个描述符展平为一维。这是已有实现覆盖的范围。F16、BF16、带 stride、右输入广播均需分别验证显式 `AddOp_`。例如带行间隙的 view 必须保留真实 stride，沿用连续路径的展平方式会写到间隙。当前 SDK 的两个算子声明只能确认接口存在。每个拟开放的原地布局要分别验证 F32、F16、BF16。若该布局仅验证了 F32，统一且无 dtype 分支的原地路径尚不能对这个布局承诺三种类型均可用。若板测表明三者能力不同，需要明确调整支持范围或分派策略，不能把 F32 结果推广到另外两类。

无输出 copy 的方案会缩小现有基线通过临时输出来覆盖的别名范围。由分配器复用 `src1` 的普通 ADD 也可能触发这个边界。现有 AllSpark 图执行入口在节点执行失败时触发断言并中止进程。启用该方案前应使用正常的图分配流程回归模型，确认运行中出现的地址复用关系都在已验证范围内。[AllSpark 图执行入口](../src/ggml-allspark/ggml-allspark.cpp)

两条路径均使用 `alpha = 1` 和后端 stream。调用 `ExecutorASync` 前，把具体算子对象及其输入输出描述符交给 `ctx.inflight` 持有。成功入队后，workspace 按现有池规则供同一 stream 有序复用，后继节点按流顺序读取 `dst`。若提交返回失败或抛出异常，可能已有工作入队，已延迟释放的资源须保留到同步清理。在同一节点上重试另一种算子可能重复更新原地结果。[AllSpark 提交与临时池](../src/ggml-allspark/allspark_ops.cpp)

## 3. 广播支持范围

**设计支持 `src1` 按 GGML 规则向 `src0` 广播或重复。** 对非空张量，`dst` 与 `src0` 同形，各维满足 `src0.ne[d] % src1.ne[d] == 0`。这属于 ADD 的形状语义，与 dtype 过滤无关。下面的形状按 GGML 的维度顺序书写，第一维是 `ne[0]`。[GGML 的 ggml_can_repeat](../src/ggml.c) · [CPU 的逐维索引](../src/ggml-cpu/binary-ops.cpp)

| `src0` | `src1` | 预期含义与描述符处理 |
| --- | --- | --- |
| `[4,3]` | `[4,3]` | 同形逐元素相加。各自保留真实 stride。 |
| `[4,3]` | `[1]` 或 `[4,1]` | 标量或单例维广播。`[4,1]` 的四个值用于全部三行。 |
| `[6]` | `[2]` | 若右输入为 `[u,v]`，对应加数依次为 `u,v,u,v,u,v`。把该轴拆成三组、每组两个元素；右输入在组维长度为一。 |
| `[6,4]` | `[2,2]` | 两个维度分别重复三次和两次。右输入在坐标 `(i,j)` 取 `(i % 2, j % 2)`。 |
| `[5]` | `[2]` | 不能整除，普通 `ggml_add` 建图时已违反 `ggml_can_repeat`。 |

AllSpark 可复用已有的 `ggml_allspark_prepare_binary`。遇到单例轴时直接用描述符表达广播；遇到非单例整倍重复时，为三个描述符按同一规则拆轴，使 ACLIB 能在新增的轴上广播。适配层无需把 `src1` 复制、铺满至输出大小。CANN 的 `bcast_shape` 也会为需要重复的形状调整描述符。直接写入版本尤其要保留 **输出自己的 stride**，即使 `dst` 与 `src0` 同形，也可能具有不同的物理布局。四个非单例维度都要重复时，拆轴后最多产生八个描述符轴。现有布局数组可容纳八轴，目标 SDK 对该秩数及步长的执行能力仍须实测。已有广播测试可用于验证索引。原地广播要单独验证 `AddOp_` 能接受拆轴后的输入和同址输出。普通 `AddOp` 的广播用例通过只覆盖独立输出路径。[AllSpark 布局准备](../src/ggml-allspark/op_tensor.cpp) · [CANN 广播准备](../src/ggml-cann/aclnn_ops.cpp)

## 4. 从现有实现到目标调用

评审基线为 `15122b9f`。该提交对满足条件的原地 F32 使用 `AddOp_`，对其他输入输出重叠使用临时输出；独立输出可直接写。当前本地工作树另有实验改动，`ggml_allspark_add` 先向紧凑的 `sum` 写结果，再按布局写回 `dst`，执行前也还有 dtype 组合检查。上述两种实现都与本设计有差异。文档中的直接写入规则是后续实现目标。

| 位置 | 落实设计时的职责 |
| --- | --- |
| [ggml-allspark.cpp](../src/ggml-allspark/ggml-allspark.cpp) | 保留 `GGML_OP_ADD` 的 `return true` 和现有图执行入口。 |
| [构建探针](../src/ggml-allspark/CMakeLists.txt) | 要实现表中“仅构建普通 ADD”的情形，需要保留必需的普通 ADD 编译链接检查，并单独探测 `AddOp_` 的构造、workspace 和执行符号。原地探针失败时，在编译期排除对该类型的引用。基线把两者放在同一个必需探针中，当前工作树只探测普通 ADD。探针通过只说明头文件和库可链接。 |
| [执行对象](../src/ggml-allspark/common.h) | 当前在途记录只持有 `unique_ptr<AddOp>`。两个入口均可用时可复用基线的 `variant` 保存实际提交的算子，沿用同一套提交和同步清理逻辑。 |
| [op_tensor.cpp](../src/ggml-allspark/op_tensor.cpp) | 分别映射三个张量的 dtype 和布局。将 GGML 字节 stride 换算为各自的元素 stride；view 的 `data` 已含偏移。移除实验性的 dtype 组合检查时，保留其中的节点和源指针检查。单个张量映射得到 `kDefault` 时应在构造描述符前报错。保留描述符可表示性、形状、跨度和设备存储检查。提供已验证的布局和跨度，供提交时识别别名。 |
| [allspark_ops.cpp](../src/ggml-allspark/allspark_ops.cpp) 和 [接口说明](../src/ggml-allspark/allspark_ops.h) | 每次提交按当次设备地址与布局选 `AddOp` 或显式 `AddOp_`。检查 SDK 原地入口是否可用。输出绑定真实目标，注释列明同 dtype 支持范围。 |
| [ADD 专项测试](../tests/test-allspark-add.cpp) | 将混合 dtype 自动回退、ADD 能力查询返回 false、以及部分重叠成功写回的旧预期与本设计对齐。将输出 D2D 写回故障注入改为直接提交路径的失败验证。池测试分别统计输出临时块和 SDK workspace。 |

CPU 非量化 ADD 要求 `src0` 和 `dst` 的最内维 stride 等于各自元素大小。验证转置、间隙或别名时，先按逻辑坐标把两个输入快照复制到独立且连续的 CPU 张量，计算参考结果，再按设备输出的实际 stride 逐元素比较。CUDA 的 `ggml_cuda_op_add` 也将三个设备地址交给广播 kernel。二者可帮助核对 GGML 的逐元素语义；AllSpark 的布局、别名及错误行为仍须用所部署的 ACLIB 验证。[CPU ADD](../src/ggml-cpu/binary-ops.cpp) · [CUDA ADD](../src/ggml-cuda/binbcast.cu)

## 5. 验收方法

| 验证项 | 用例与通过条件 |
| --- | --- |
| 同 dtype 和精确原地 | F32、F16、BF16 各测独立输出、`dst == src0` 和连续两次原地 ADD。同步后逐元素核对 CPU 参考，检查原地地址保持一致。NaN 仅检查数值为 NaN，不比较其存储位。 |
| 布局与广播 | 对 `AddOp` 和 `AddOp_` 分别覆盖标量广播、单例轴广播、非单例整倍重复和转置或带行间隙的视图。独立输出还应覆盖与 `src0` 步长不同的布局。用原始输入副本计算期望值，检查输出间隙和前后哨兵。 |
| 别名拒绝 | 对 `dst` 仅覆盖 `src1`、三者同址、前后错开一元素、同址不同 stride、广播源落在输出范围内等情形，直接调用节点封装，检查返回失败、该节点的 ACLIB 提交数为零并回读目标哨兵。公共图入口的相应用例放入独立子进程，检查预期的 SIGABRT。 |
| 边界 | 空输出应跳过 ADD。相邻且不相交的输入输出区间应走独立输出路径。若两个只读输入相同、输出独立，仍只需一次普通 `AddOp`。四维各轴整倍重复应验证拆轴后的八轴描述符、CPU 对照和输出间隙。 |
| 写入路径 | 核对 ADD 提交处输出指针及描述符 stride；在输出与输入分离和原地两种情况下均应指向真实 `dst`。确认独立输出提交一次 `AddOp`，支持的精确原地提交一次 `AddOp_`，两者均为零次适配层输出 D2D 写回。显式原地图和分配器隐式复用输入的图都应覆盖。SDK workspace 单独计数。 |
| 图内消费 | 让下一节点直接消费 ADD 的 `dst`，图完成后核对最终结果。复用同一张图，分别绑定独立输出和同址输出再运行，验证算子选择和描述符使用本轮地址。 |

旧路径已有的数值通过记录包含临时输出保护。新路径需要在目标板上记录 SDK/Runtime 版本、dtype、形状、stride、别名关系及结果。原地能力探测应使用独立进程运行各个待确认组合，区分正确完成、SDK 报错和结果不一致。只有得到正确数值并确认实际调用了 `AddOp_`，该组合才能计入直接原地路径的验收结果。
