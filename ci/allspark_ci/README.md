# GX815P AllSpark CI

基于 `company/main` 的 GX815P 后端，在 x86-64 Ubuntu 24.04 runner 上运行。构建需要 Bash、Git、CMake、C/C++ 工具链、Python 3.12、binutils、curl、tar 和标准 Linux 工具。SIM、推理卡和 ASIC 复用同一组 ggml 测试目标。

| 目标 | 构建依赖 | 测试依赖 |
| --- | --- | --- |
| SIM | GX815P ACLib、SIM Runtime、SIM v21.2 | 交接包提供 ACLib、SIM Runtime 和 SIM v21.2 |
| 推理卡 | GX815P ACLib、Mirage PCIe SDK | 交接包提供 ACLib。Host IDK 提供 Runtime、inference API 和 PCIe 用户态库 |
| ASIC | AArch64 ADK 工具链、ADK Runtime SDK、GX815P AArch64 ACLib | 交接包提供 ACLib。A-core 提供板载 Runtime、inference API 和 NXMAP |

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

脚本在 `out/allspark-infer/` 创建本轮目录。Build 容器只读挂载当前工作区并从中编译，包括尚未提交的源码和测试改动。Test 由 Host 持卡锁准备本轮容器，容器校验交接清单，Host 使用 `sha256sum` 校验交接包并通过 ADB 完成板端配置检查。通过后在同一容器内复核摘要、解包并执行用例。本轮目录包含 `build-console.log`、`test-console.log` 和 `ci-run/results/` 下的报告。可运行 `bash ci/allspark_ci/run_infer.sh --help` 查看镜像、SDK 缓存、设备和 Host IDK 的覆盖参数。缓存默认位于 `~/.cache/ggml/allspark-infer`，其中 `downloads/` 保存 Runtime 包。推理卡 CI 每轮 Build 从与 PyTorch Infer 相同的地址下载 `debug/aclib-debug-gx815p-ubuntu24.04-x86_64.tar.gz`，下载凭据通过环境变量传入。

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

在每台 Test Host 上配置一次 PCIe 到 ADB 的映射。将 [映射模板](config/infer_cards.example.json) 中的空 `adb_serial` 换成已核对的设备序列号，保存为 `/etc/ggml/allspark/infer_cards.json`，并允许 Jenkins agent 用户读取。多卡 Host 为每个 PCIe 设备填写独立条目，不能按 `adb devices -l` 的输出顺序推断对应关系。模板默认只读。

可在执行 `run_infer.sh` 的 Host 环境中设置 `ALLSPARK_INFER_CARD_CONFIG` 覆盖默认路径。显式指定的文件不可读或无效时直接报错。通过 `ALLSPARK_PCIE_DEVICE` 选择分配的卡，默认使用 `/dev/nxc2c_pcie_c0`。以下为共享卡示例。

```json
{
    "/dev/nxc2c_pcie_c0": {
        "adb_serial": "assigned-board-serial",
        "apply": false
    }
}
```

Test Host 需要 Docker、本地 ADK 镜像、Host IDK、`flock`、`npu-smi`、`sha256sum`、ADB 和 Python 3.8 或更高版本。板端需要 Python 3。Build 和 Test 容器使用镜像内的 Python 3.12。可通过 `ALLSPARK_INFER_ADB_PORT` 指定 Host ADB 服务端口。

节点初始化后，以 Jenkins agent 的执行用户运行只读诊断。

```bash
bash ci/allspark_ci/run_infer.sh doctor
```

`doctor` 检查映射、Host 工具、设备节点、IDK 和 Docker 镜像，随后持物理卡锁检查 chip 0 空闲状态、ADB 连接和实际使用的 profile。即使配置了 `apply: true`，诊断也只读。当前值未达到要求时退出 2，不启动容器、不构建、不运行测试。专用卡需要自动更新时可直接运行正式流程。

同机 Build/Test 在下载和编译前先做 Host 静态检查，可单独运行 `bash ci/allspark_ci/run_infer.sh check-host --run-dir "$RUN_DIR"`。此时不占用物理卡，不连接 ADB。独立的 `run.sh build --target infer` 不需要推理卡配置。若 Build 成功后 Test 失败，在相同提交和 Host 环境下使用日志中的重试命令复用原交接包。

正式 Test 持卡锁校验交接包，重新读取映射，确认 chip 0 上没有 `npu_worker` 后再通过 ADB 访问板端 `/etc/config/art/async_copy_buffer_config.json`，并持锁到测试容器退出。

- **CI 专用卡**默认使用 `apply: true`，可省略 `apply`。将所有 profile 的 `kernelbuffer_size` 设为整数 `256` MiB，补齐缺失的字段。值全部符合时直接通过。需要更新时，脚本保留原配置备份、属主和权限，原子替换后回读所有 profile。读回失败时尝试恢复备份并终止测试。
- **共享卡**需显式设置 `apply: false`。只读检查 CI 使用的 profile，按板端进程名、板端环境指定的 profile、`default` 的顺序匹配。`worker` 默认为 `npu_worker`，`profile_env` 填写板端启动器实际为该进程设置的 `RUNTIME_ASYNC_COPY_BUFFER_CONFIG_PROFILE`，未设置时留空。选中的 profile 未配置为 `256` MiB 时报告 `INFRA_FAIL`。

Test 报告的 `card_config` 包含卡、chip 和读回结果。专用卡还记录各 profile 的原值和已更新的 profile 列表，共享卡记录选中的 profile 及其检查值。真机验收时，从当轮板端 `allspark_runtime.log` 核对 `kernelbuffer_size[268435456]`，并检查该测试窗口内是否新增 `RegisterFatBin` 或 `kernelBufferSegAllocator_ AllocMulti failed`。

## 必跑用例与报告

SIM、推理卡和 ASIC CI 自动构建、打包并运行 `tests/allspark-tests/` 下的每个 `.cpp` 测试。每个源文件应包含独立的 `main()`，可执行文件与源文件同名，去掉 `.cpp` 后缀。新增测试文件会自动进入 CI 清单。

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

## ASIC 板端 CI

`run_asic.sh` 在构建机生成 AArch64 交接包，经上位机 NFS 部署，由 N93P A-core 原生运行。Build 使用 ADK Runtime SDK 和 AArch64 ACLib。Test 使用板载 `/usr/local/lib` 的 Runtime、inference API、NXMAP 以及交接包里的 ACLib。

```bash
export ALLSPARK_ASIC_TOOLCHAIN_FILE=/path/to/adk-aarch64.cmake
export ALLSPARK_ASIC_CONFIG=/path/to/asic-boards.json
export ALLSPARK_ASIC_BOARD=p1a
bash ci/allspark_ci/run_asic.sh
```

工具链文件需设置 AArch64/Linux、目标编译器和板卡匹配的 sysroot。ASIC Build 使用 CMake 3.24 及以上版本。通过 `bash ci/allspark_ci/run.sh config --target asic` 查看选包结果。`GX815P_RUNTIME_SHA256` 和 `ALLSPARK_ACLIB_SHA256` 可固定下载包的摘要。

板卡配置使用 SSH alias 或已配置的 `user@host`。上位机和 A-core 上的两个路径需指向同一个预置 NFS 共享目录，且允许传输账户及板端账户写入对应的运行和结果目录。SSH 使用当前账号的配置和已配置的认证。该板端账户需要 Python 3.12、`ldd`、`fuser`、`findmnt`，并能访问 NPU 和读取 `dmesg`。

```json
{
  "p1a": {
    "jenkins_resource": "site-n93p-p1a",
    "host_ssh": "asic-upper-p1a",
    "board_ssh": "asic-acore-p1a",
    "host_runs_root": "/srv/nfs/ggml-asic/runs",
    "board_runs_root": "/mnt/ggml-asic/runs",
    "runtime_lib_dir": "/usr/local/lib",
    "npu_device": "/dev/nnp0",
    "kernelbuffer_policy": "check"
  }
}
```

共享板默认只读检查各用例实际选中的 kernel buffer profile。板端通过环境变量选 profile 时，在配置中填写 `profile_env`。仅专用板可配置 `"dedicated": true` 和 `"kernelbuffer_policy": "apply"`，允许持锁备份后把各 profile 更新到 256 MiB。配置 `runtime_log` 指向板端 Runtime 日志的绝对路径，可额外捕获该文件在本轮新增的记录。若站点固定了板载库版本，可在 `runtime_sha256` 中按动态链接器实际解析的库名配置预期 SHA-256，例如以 `libruntime.so` 或 `libnxmap.so.1.0` 为键。默认记录板载库路径和实收摘要。

Jenkins 可独立构建和测试。Build 阶段保存 `payload.tgz`、`prepared.json` 和 Build 输出的 manifest SHA-256。Test 阶段使用站点分配的同板 Jenkins 资源锁，恢复产物，在同提交的 checkout 执行 Test，并发布 `results/junit.xml`、归档 `results/` 和控制台日志。A-core 上还会与 PyTorch runner 共用本地板锁。

```bash
# Build agent
export ALLSPARK_RUN_ID=asic-build-123
export ALLSPARK_EXPECTED_COMMIT="$(git rev-parse HEAD)"
ALLSPARK_SOURCE_MODE=checkout bash ci/allspark_ci/run.sh build --target asic --run-dir "$RUN_DIR"
sha256sum "$RUN_DIR/prepared.json"

# Test agent, with ALLSPARK_RUN_ID and ALLSPARK_EXPECTED_COMMIT from Build
export ALLSPARK_PREPARED_SHA256="$BUILD_MANIFEST_SHA256"
bash ci/allspark_ci/run_asic.sh test --run-dir "$RUN_DIR"
```

一键运行的输出位于 `out/allspark-asic/manual.*/`。Build 日志为 `ci-run/build.log`，Test 控制台为 `test-console.log`，设备侧证据保存在 `ci-run/results/attempt-*/results/board/`。共用交接摘要会在控制端和解包前分别核验。SSH 中断且无终态报告时，先从本轮 `remote_run` 核对板端结束状态，板端依靠本地设备锁和用例超时限制并发与残留任务。
