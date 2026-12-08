# AllSpark 单 stream 异步传输与 event 设计（修订稿）

审查基线为 ggml `86d7a341` 和本地 AllSpark Runtime `f8fdac676`。下文是实现与验收方案。板端 Host Runtime 的行为需要在目标 SDK 上验证。

## 1. 单 stream 的范围

每个 AllSpark backend 实例拥有一条 `ctx.stream`。H2D、D2D、ADD、ADD 写回、D2H 和 event record 都提交到这条流。例子中先上传两个输入，再提交 ADD、下载输出，最后调用一次 `ggml_backend_synchronize(backend)`，此时 host 可读结果。中间各步由同流顺序保证正确性，可以省去逐步同步和逐步 record。

同一物理设备可以初始化两个 backend，各自拥有独立 stream。当前版本只加速同一实例内的 D2D。两个实例之间继续走 ggml 的同步复制路径。CANN 的相关接口使用 `stream()`，默认索引为 0。AllSpark 可直接使用已有 `ctx.stream`。本期不增加 copy stream、stream 数组或内部 `copy_event`。[AllSpark 初始化](../src/ggml-allspark/ggml-allspark.cpp) · [CANN stream 定义](../src/ggml-cann/common.h) · [CANN 传输与 event 回调](../src/ggml-cann/ggml-cann.cpp) · [CUDA 同实例与跨实例 D2D 分支](../src/ggml-cuda/ggml-cuda.cu)

## 2. 异步传输可以独立交付

| ggml 回调 | 当前版本的行为 |
| --- | --- |
| `set_tensor_async` | 校验后调用 `ctx.memcpy_async((char *)tensor->data + offset, data, size, rtMemcpyHostToDevice, ctx.stream)`。 |
| `get_tensor_async` | 校验后调用 `ctx.memcpy_async(data, (const char *)tensor->data + offset, size, rtMemcpyDeviceToHost, ctx.stream)`。 |
| `cpy_tensor_async` | 仅接受 `backend_src == backend_dst` 的 AllSpark 实例和该设备上的两个 AllSpark buffer。空跨度或完全同址直接成功。其余合法且不重叠的范围提交同流 D2D。 |
| `set/get_tensor_2d_async` | 专用回调保留空值。公共层已经逐行调用一维异步接口，需验证两个方向的行步长与非零起始 offset。 |
| 设备能力 | 在目标 Runtime 验证传输后设置 `caps.async = true`。pinned host buffer 和 events 是独立能力。 |

**校验与布局。** 在转换私有 buffer context 之前，先取得 view 的 root buffer，验证 buffer 属于 AllSpark。复用 `ggml_allspark_nbytes`、`ggml_allspark_buffer_range` 和 `ggml_allspark_tensor_storage` 的已有规则核对分配范围、view 地址和设备号，再选择 `ctx.device`。子范围使用 `offset <= span && size <= span - offset`。传输地址从 `tensor->data` 加字节 offset，view 地址已经含 `view_offs`。复制完整同布局 tensor 时按存储跨度搬运，含 stride 间隙。量化 tensor 按现有存储字节往返，测试独立于量化算子支持。大小为零时跳过 Runtime 调用，可以使用空的 host 指针。公共异步 set/get 在回调前仍要求 `tensor->data != nullptr`。[AllSpark buffer 校验与同步复制](../src/ggml-allspark/ggml-allspark.cpp) · [跨度计算](../src/ggml-allspark/op_tensor.cpp) · [ggml 公共入口](../src/ggml-backend.cpp)

**host 数据的所有权。** H2D 完成前，调用方须保持 host 源区间有效且内容稳定。D2H 完成前，调用方须保持目标区间有效，并延后对该区间的读写。两端的设备存储同样须活到最后一次使用完成。完成点可以是 backend 同步，或将来在传输之后 record 的 event 同步。普通 host 内存也要测试。Runtime 有 staging、重叠检查及调试同步分支，能承诺的是 AllSpark 回调在成功提交后不主动同步整流。

**拒绝和报错。** `false` 只表示尚未提交任何复制，调用方可以安全走后备路径。典型情形是不同实例、不同设备、非 AllSpark buffer 和部分重叠。部分重叠会先由公共层同步，再由现有同步 buffer 回调拒绝直接 D2D，最后经 host 临时区复制。不同布局违反公共 `ggml_backend_tensor_copy_async` 的入口断言。内部回调可防御性拒绝，但调用方不能依赖公共层转换布局。损坏的 AllSpark view 或越界访问也不能作为可恢复的复制用例。校验通过后，设备选择或 Runtime 提交失败应报告方向、设备、大小并沿用致命错误处理，避免二次提交。[ggml 复制入口和后备路径](../src/ggml-backend.cpp)

## 3. 开放 event 的条件

当前本地 Runtime 的 `src/apic.cpp` 中，`rtStreamWaitEvent` 直接返回 `rtErrorNotYetImplemented`。因此当前 SDK 配置保留空的 backend record/wait 和 device new/free/synchronize 回调，`caps.events = false`，公共 `ggml_backend_event_new(dev)` 自然返回空。即使本 backend 仅有一条流，公开的 `event_wait(backend, event)` 仍可能收到同卡另一实例记录的 event。按设备号直接返回成功会放过未完成的生产者。[ggml event 回调契约](../src/ggml-backend-impl.h)

在开放完整 event 前，Runtime 需要满足以下条件。

1. **record 失败可见。** `src/api_impl.cpp` 的 `ApiImpl::EventRecord` 忽略 `event->Record(stream)` 的结果，直接返回 `PreSubmitTask()`。先传播 record 错误，只有成功才继续预提交，同时检查 `src/event.cpp` 中冻结当前工作段的返回值。否则 host 可能等待到上一次成功的 record。
2. **wait 绑定调用时的那次 record。** `Event::Wait` 构造 record/wait 节点对。Runtime 还要让生产流推进到该 record，将等待点接入消费流，并使其后续任务遵守依赖。当前 `src/stream.cpp` 的 `ProcMarkNodes` 和 `LaunchMarkNode` 需一并核对。同流等待可利用 FIFO，未 record 的等待可立即完成。两者都无法验证跨实例依赖。
3. **复用和销毁安全。** 同一 event 再次 record 只能影响后续调用。先前已提交的 wait 仍应等待原来的 record。等待和销毁须能处理未 record 的 event，因为 scheduler 在首轮就可能触达新 slot。`DestroyEvent` 查询最后一次 record 的完成状态，尚不足以证明所有消费流已经释放引用。Runtime 要保证已排队 waiter 的引用在消费结束前有效，并传播真实的执行错误。

**能力发布。** 优先使用已验收的 Runtime 版本或明确的运行期能力标识。CMake 编译链接只确认 SDK 有所需接口；未 record 的 event 上 wait 成功只说明空等待可返回。版本和能力都无法可靠识别时保留关闭。设备级 `get_props` 与 `event_new` 应共享同一能力判定，在第一次 backend 初始化前即可得到一致结果。scheduler 会直接调用 `event_new`。仅设置 `caps.events = false` 不能阻止它使用非空 event。[scheduler 创建 event](../src/ggml-backend.cpp) · [现有设备属性注册测试](../tests/test-allspark.cpp)

**启用后的五个回调。** 在创建设备上调用 `rtEventCreate`，使 `ggml_backend_event.device` 指向注册设备。record/wait 在匹配的 AllSpark 设备和 Runtime context 中执行，分别调用 `rtEventRecord(handle, ctx.stream)` 和 `rtStreamWaitEvent(ctx.stream, handle, 0)`。先检查 event 来源和设备，再解释私有 handle；本期支持范围限同设备可互操作的 context。公开 wait 返回 void，对超出该范围的调用给出明确诊断。host 等待走 `rtEventSynchronize`，销毁走 `rtEventDestroy`。两者从 event 所属设备选择上下文。已声明支持后发生的 Runtime 错误须报告。避免在 event 内长期持有会随 backend 析构失效的裸 backend 指针。

**资源回收。** 对于 `Graph A → Event A → Graph B`，等待 A 只证明此前的工作已完成，B 仍可能持有 ACLIB 对象和 workspace。event 同步不清空 `ctx.inflight`，也不调用 pool 的整体回收或裁剪。现有 backend 全流同步继续负责整体回收。验收应覆盖长期只等 event 时在途对象的增长；如需有界回收，按已完成的提交前缀释放，或在明示的边界执行整流同步。[AllSpark 全流同步和池回收](../src/ggml-allspark/ggml-allspark.cpp) · [算子提交与持有](../src/ggml-allspark/allspark_ops.cpp)

## 4. scheduler 的实际行为

| 调用路径 | 顺序及其影响 |
| --- | --- |
| 直接调用公共 `tensor_copy_async` | 先尝试目标 backend 的回调。返回 false 后，同步源、目标 backend，再做同步复制。 |
| scheduler 用户输入 | 先在 host 等目标 slot 的 event 或同步目标 backend，然后立即同步复制，保证调用方可以复用输入。 |
| scheduler 普通 split 输入 | 先在目标流等 slot event（缺 event 时同步目标 backend）。符合条件的 host weight 可进入已有 copy callback。随后若尝试异步复制并被拒绝，则同步源 backend，再在 host 等目标 slot 的 event 或同步目标 backend，最后同步复制。 |
| 无输入的跨 backend split | 在可能复用分配区间的边界，host 等前一 backend 的对应 slot event，缺 event 时同步前一 backend。 |
| `parallel=false` | 一个 slot，不创建 scheduler event。显式异步 set/get 和图计算的提交方式仍由 backend 回调决定。 |

`parallel=true` 时默认四个 slot，可由编译配置覆盖。每个 split 提交后在该 backend 的当前 slot 上 record。slot 数是可轮换的缓冲份数，不会创建相应数量的 stream。本期普通 CPU↔AllSpark split 的 `cpy_tensor_async` 仍会被拒绝；event 可缩小目标侧部分 host 等待的范围，不能据此承诺 CPU↔设备传输与计算重叠。[scheduler 复制与执行](../src/ggml-backend.cpp)

草案中的后续跨实例 copy 还有一条缺失依赖。若目标旧任务仍在读 `dst`，仅按“源流 copy → 源流 record → 目标流 wait”安排，目标旧读和源流覆盖仍可能并发。以后扩展时必须先保证目标区间可写，再允许源流复制，最后约束目标消费者。本期跨实例返回 false，沿用已有同步路径。

## 5. 修改位置与验收

| 阶段 | 拟改位置 | 通过条件 |
| --- | --- | --- |
| 单 stream 传输 | `src/ggml-allspark/ggml-allspark.cpp`、`tests/test-allspark.cpp`、`tests/test-allspark-add.cpp` | 更新注册测试中目前写死为假的 async 断言；以公共 API 提交 H2D → ADD → 同流 D2D → D2H，最终只同步一次并比对 CPU。用已有 `memcpy_async` 和 `synchronize_stream` 注入点核对传输方向、stream、调用次数和故障处理。 |
| 传输边界 | 扩展现有 copy/view 用例 | 覆盖非零 offset、零长度、带间隙 view、量化原始字节、二维逐行、精确别名、同分配不重叠、部分重叠的公共 fallback、同卡两个 backend、CPU↔AllSpark。比较完整字节区域和边界哨兵。 |
| Runtime event | Runtime 的 `apic.cpp`、`api_impl.cpp`、`event.cpp`、stream 调度路径及相应 UT | 用两个各持一条流的实例或两条 Runtime 测试流。受控地延后生产者，在 host 未等待生产者的情况下提交 wait 和消费任务；释放生产者后只等消费流并核对结果。以移除 wait 的对照验证测试能识别缺失依赖，不以拷贝耗时或偶然调度顺序判成功。覆盖首次空 event、多次 record、多个 waiter、带 pending waiter 的销毁及错误传播。 |
| ggml event 集成 | `ggml-allspark.cpp` 的两张接口表与设备能力、按 SDK 需要调整 AllSpark CMake 检查、现有注册及调度测试 | 分别验证支持和不支持的配置。覆盖 backend 初始化前查能力、stream 内 D2H 后 record 并只等 event 即可读 host 数据、等待 A 后 B 仍持有对象、parallel 开关及超过实际 slot 数的多轮复用。保留 OOM、失败写回和池复用回归。 |

传输阶段与 event 阶段分别报告模拟器和目标板结果。后者额外核对实际加载的 Host Runtime 及其设备端实现。单流数值正确、SDK 有导出符号、未 record 的 wait 成功，都不足以单独验收跨流依赖。
