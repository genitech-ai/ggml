# GX815P AllSpark CI

基于 `company/main` 的 GX815P 后端，在 x86-64 Ubuntu 24.04 runner 上运行。构建需要 Bash、Git、CMake、C/C++ 工具链、Python 3.12、binutils、curl、tar 和标准 Linux 工具。SIM 与推理卡复用同一组 ggml 测试目标。

| 目标 | 构建依赖 | 测试依赖 |
| --- | --- | --- |
| SIM | GX815P ACLib、SIM Runtime、SIM v21.2 | 交接包提供 ACLib、SIM Runtime 和 SIM v21.2 |
| 推理卡 | GX815P ACLib、Mirage PCIe SDK | 交接包提供 ACLib。Host IDK 提供 Runtime、inference API 和 PCIe 用户态库 |

## Jenkins

在 Jenkins agent 的 ggml checkout 根目录执行对应命令。设置 `ALLSPARK_SOURCE_MODE=checkout` 后，构建前会校验已跟踪文件与 checkout 的提交一致。推理卡使用带 Docker、PCIe 设备和 Host IDK 的 agent。

```bash
ALLSPARK_SOURCE_MODE=checkout bash ci/allspark_ci/run_sim.sh
ALLSPARK_SOURCE_MODE=checkout bash ci/allspark_ci/run_infer.sh
```

两条命令用于各自的 Jenkins 作业。将制品下载凭据通过 Jenkins 凭据绑定提供给 `ALLSPARK_ARTIFACTORY_PASSWORD`，或在 agent 上预置下文所述的 SDK 缓存。为推理卡 agent 配置下文的 PCIe 到 ADB 映射。Jenkins 工作区需能访问 `ci/allspark_ci/`。SIM 与推理卡的结果分别保存在 `out/allspark-sim/` 和 `out/allspark-infer/`。

Build 从环境变量 `ALLSPARK_ARTIFACTORY_PASSWORD` 或 `ARTIFACTORY_PASSWORD` 读取下载密码。需要自定义账号时，设置 `ALLSPARK_ARTIFACTORY_USER`。

## 本地与手动运行

```bash
bash ci/allspark_ci/run_sim.sh
```

本地 SIM 直接从当前工作区构建，包括尚未提交的源码和测试改动。如通过 `ALLSPARK_SIM_REF` 指定与当前 `HEAD` 不同的提交，脚本会为该提交创建独立 checkout。SIM 和推理卡的构建源码都需要包含 `tests/allspark-tests/`。每轮结果写入 `out/allspark-sim/manual.*/ci-run/results/`。SDK 缓存默认位于 `~/.cache/ggml/allspark-sim`，`downloads/` 存放 Runtime 和 SIM 归档，`aclib.tar.gz` 可提供本地 ACLib 归档。

可用 `bash ci/allspark_ci/run.sh config --target sim` 查看所选 SDK，将 `sim` 改为 `infer` 可查看推理卡配置。

在推理卡 Host 上，从 ggml 仓库执行以下命令即可完成 Build 和 Test：

```bash
bash ci/allspark_ci/run_infer.sh
```

脚本在 `out/allspark-infer/` 创建本轮目录。Build 容器只读挂载当前工作区并从中编译，包括尚未提交的源码和测试改动。Test 由 Host 获取卡锁并完成板端配置检查，再启动容器校验构建产物和执行用例。本轮目录包含 `build-console.log`、`test-console.log` 和 `ci-run/results/` 下的报告。可运行 `bash ci/allspark_ci/run_infer.sh --help` 查看镜像、SDK 缓存、设备和 Host IDK 的覆盖参数。缓存默认位于 `~/.cache/ggml/allspark-infer`，其中 `downloads/` 保存 Runtime 包。推理卡 CI 每轮 Build 从与 PyTorch Infer 相同的地址下载 `debug/aclib-debug-gx815p-ubuntu24.04-x86_64.tar.gz`，下载凭据通过环境变量传入。

需要在不同机器分别执行 Build 和 Test 时，从待测提交的干净 checkout 构建，并指定唯一的 run ID。

```bash
export ALLSPARK_RUN_ID=manual-infer-123
export ALLSPARK_EXPECTED_COMMIT=$(git rev-parse HEAD)
bash ci/allspark_ci/run.sh build --target infer --run-dir "$PWD/out/$ALLSPARK_RUN_ID"
sha256sum "$PWD/out/$ALLSPARK_RUN_ID/prepared.json"
```

将 `payload.tgz` 和 `prepared.json` 拷贝到 Test runner，在相同提交的 checkout 上沿用 Build 的 run ID 和预期提交。将 `ALLSPARK_PREPARED_SHA256` 设为上一步输出的哈希。Test 入口使用与同机 Build/Test 相同的物理卡锁和板端检查，并只读挂载 Host IDK。Host IDK 默认路径是 `/usr/local/idk`，可通过 `GX815P_HOST_IDK_ROOT` 或 `IDK_ROOT` 覆盖。

```bash
bash ci/allspark_ci/run.sh verify --target infer --run-dir "$RUN_DIR"
bash ci/allspark_ci/run_infer.sh test --run-dir "$RUN_DIR"
```

Build 在 `prepared.json` 中记录 `source_mode`、提交 SHA、run ID、目标、必跑命令、单项超时和归档哈希。在 `worktree` 模式下，提交 SHA 表示构建时的基础 `HEAD`，归档哈希标识实际构建产物。请在构建期间保持工作区内容稳定。Test 核对提交、run ID、目标和测试清单。SIM 随后直接解包执行，Infer 在解包前还会复算 `payload.tgz` 的 SHA-256。通过 `ALLSPARK_CASE_TIMEOUT` 在 Build 时指定单项超时，默认为 600 秒。

推理卡 Build 使用 Mirage SDK 和 Debug ACLib。默认仅记录两份归档的实收 SHA-256，采用发布方提供的 Runtime 和 ACLib 组合直接构建。需要固定制品时，可显式设置 `GX815P_INFER_RUNTIME_SHA256` 和 `ALLSPARK_ACLIB_SHA256`。上卡 Test 用 `ldd -r` 检查 Host IDK 的库与符号。PCIe 库版本由动态链接器根据依赖选择，报告记录实际加载库的 SHA-256。

## 推理卡 Device Runtime 配置

将 `ALLSPARK_INFER_CARD_CONFIG` 指向 Test Host 上的 JSON 文件，按分配的 PCIe 设备填写已核对的 ADB 序列号。Test Host 需要 `npu-smi`、ADB 和 Python，板端需要 Python 3。ADB 使用 Host 上已配置的服务，可通过 `ALLSPARK_INFER_ADB_PORT` 指定服务端口。映射示例中的序列号需替换为对应设备的实际值。

```json
{
    "/dev/nxc2c_pcie_c0": {
        "adb_serial": "assigned-board-serial",
        "apply": true
    }
}
```

Host 在读取板端 `/etc/config/art/async_copy_buffer_config.json` 前锁定该物理卡、确认 chip 0 上没有 `npu_worker`，并持锁到测试容器退出。

- **CI 专用卡**使用 `apply: true`。将所有 profile 的 `kernelbuffer_size` 设为整数 `256` MiB，补齐缺失的字段。值全部符合时直接通过。需要更新时，脚本保留原配置备份、属主和权限，原子替换后回读所有 profile。读回失败时尝试恢复备份并终止测试。
- **共享卡**使用默认的 `apply: false`。只读检查 CI 使用的 profile，按板端进程名、板端环境指定的 profile、`default` 的顺序匹配。`worker` 默认为 `npu_worker`，`profile_env` 填写板端启动器实际为该进程设置的 `RUNTIME_ASYNC_COPY_BUFFER_CONFIG_PROFILE`，未设置时留空。选中的 profile 未配置为 `256` MiB 时报告 `INFRA_FAIL`。

Test 报告的 `card_config` 包含卡、chip 和读回结果。专用卡还记录各 profile 的原值和已更新的 profile 列表，共享卡记录选中的 profile 及其检查值。真机验收时，从当轮板端 `allspark_runtime.log` 核对 `kernelbuffer_size[268435456]`，并检查该测试窗口内是否新增 `RegisterFatBin` 或 `kernelBufferSegAllocator_ AllocMulti failed`。

## 必跑用例与报告

SIM 和推理卡 CI 自动构建、打包并运行 `tests/allspark-tests/` 下的每个 `.cpp` 测试。每个源文件应包含独立的 `main()`，可执行文件与源文件同名，去掉 `.cpp` 后缀。新增测试文件会自动进入 CI 清单。

- `test-allspark` 检查后端注册和设备初始化。
- `test-allspark-add` 跑 ADD 专项，覆盖 CPU 对照、广播、原地计算、内存重叠和非法操作数。
- `test-allspark-backend` 跑后端回归，覆盖搬运、内存池、异步执行、视图和错误处理。
- `test-allspark-mul` 和 `test-allspark-sub` 分别跑 MUL 和 SUB 专项，并与 CPU 结果对照。

ggml 原生 ADD 测试保留为手动诊断入口。

每轮 Test 在 `results/` 保留用例日志、`final-result.json` 和 `junit.xml`，推理卡另保留 `ldd` 输出。Test 前置失败会把受阻用例标为 `NOT_RUN`。全部必跑用例通过时返回 `0`，测试失败或超时返回 `1`，交接或测试环境失败返回 `2`，取消返回 `130`。推理卡运行也会检查 kernel 注册失败日志。验收逐算子真机执行时，需关联当轮设备侧 trace。

## 依赖来源与更新

`script/` 提供 Runtime、SIM 和 ACLib 的安装脚本。Ubuntu 24.04 SIM CI 每轮 Build 从配置的 `newest` URL 下载当前 Runtime，记录实收 SHA-256 并按内容归档。SIM ACLib 和 SIM v21.2 模拟器归档默认仅记录实收摘要。复用已安装的 SIM v21.2 时，安装器会按 `source.tsv` 中已记录的摘要检查 `libjarvis.so`。

依赖安装脚本使用 `GX819X`、`GX819U`、`GX819C`、`GX815P`、`GX815E` 作为芯片参数。默认 SIM 分别配置给 `GX819X`（v20）、`GX815P`（v21.2）和 `GX815E`（v21.3）。CI 的实际测试目标为 `GX815P`。

安装脚本生成的 `allspark_env.source` 通过 `ALLSPARK_RUNTIME_ROOT` 指向包含 `output/` 的安装目录。存在 GCCL 库时，通过 `ALLSPARK_GCCL_LIB` 记录其路径。

`ALLSPARK_DEPENDENCY_CACHE_DIR` 保存按摘要归档的 SIM Runtime，并可复用模拟器和推理卡 Runtime 归档。通过 `ALLSPARK_ACLIB_TARBALL` 可指定本地 ACLib 归档，显式设置 `ALLSPARK_ACLIB_SHA256` 可固定其摘要。`ALLSPARK_RUNTIME_VERSION_FILE` 可指定另一份依赖配置，例如为 SIM v21.2 提供期望的归档摘要。
