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

两条命令用于各自的 Jenkins 作业。将制品下载凭据通过 Jenkins 凭据绑定提供给 `ALLSPARK_ARTIFACTORY_PASSWORD`，或在 agent 上预置下文所述的 SDK 缓存。推理卡 agent 使用独占单卡，板端 SSH 复用 PyTorch Infer 的密码文件。Jenkins 工作区需能访问 `ci/allspark_ci/`。SIM 与推理卡的结果分别保存在 `out/allspark-sim/` 和 `out/allspark-infer/`。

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

脚本在 `out/allspark-infer/` 创建本轮目录。Build 容器只读挂载当前工作区并从中编译，包括尚未提交的源码和测试改动。Test 由 Host 持卡锁准备本轮容器，容器校验交接清单，Host 使用 `sha256sum` 校验交接包并通过 SSH 完成板端配置检查。通过后在同一容器内复核摘要、解包并执行用例。本轮目录包含 `build-console.log`、`test-console.log` 和 `ci-run/results/` 下的报告。可运行 `bash ci/allspark_ci/run_infer.sh --help` 查看镜像、SDK 缓存、设备和 Host IDK 的覆盖参数。缓存默认位于 `~/.cache/ggml/allspark-infer`，其中 `downloads/` 保存 Runtime 包。推理卡 CI 默认每轮 Build 下载 ACLib，下载凭据通过环境变量传入。离线构建可将 `ALLSPARK_ACLIB_TARBALL` 设为已挂载的 SDK 缓存目录内的归档绝对路径，配合 `ALLSPARK_ACLIB_SHA256` 校验。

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

推理卡 Build 使用 Mirage SDK 和 ACLib。默认仅记录两份归档的实收 SHA-256，采用发布方提供的 Runtime 和 ACLib 组合直接构建。需要固定制品时，可显式设置 `GX815P_INFER_RUNTIME_SHA256` 和 `ALLSPARK_ACLIB_SHA256`。上卡 Test 用 `ldd -r` 检查 Host IDK 的库与符号。PCIe 库版本由动态链接器根据依赖选择，报告记录实际加载库的 SHA-256。

## 推理卡 Device Runtime 配置

推理卡 Test Host 需要 Docker、本地 ADK 镜像、Host IDK、`flock`、`npu-smi`、`sha256sum`、`ssh`、`sshpass` 和 Python 3.8 或更高版本。板端需要 Python 3。Build 和 Test 容器使用镜像内的 Python 3.12。

在独占单卡 Host 上，脚本自动选取唯一的 `/dev/nxc2c_pcie_c<N>` 字符设备，并在 Test 持卡锁后重新核对。Host 必须保证板端管理地址对应这张卡。没有设备、存在多张卡或指定的 `ALLSPARK_PCIE_DEVICE` 与实际设备不符时停止运行。单独执行 `run.sh build --target infer` 不需要推理卡或板端凭据。

### 板端 SSH

沿用 PyTorch Infer 的 `root@192.168.21.100` 和 `/home/nio/.ssh/infer-device-password`。Jenkins 执行用户需要能读取这个非空密码文件，文件权限设为 `600`。可通过 `GX815P_INFER_DEVICE_PASSWORD_FILE` 指定其他路径，通过 `ALLSPARK_INFER_DEVICE_HOST` 覆盖板端主机名或地址。密码文件保存在 Host 的工作区和 SDK 缓存之外，脚本通过 `sshpass -f` 使用该文件。SSH 首次连接接受新主机密钥，已有密钥发生变化时停止连接。换卡后应先核对新主机指纹并更新 Jenkins 执行用户的 known_hosts。

```bash
# 只检查 Host 工具、设备、IDK、镜像和密码文件，不登录板端
bash ci/allspark_ci/run_infer.sh check-host --run-dir "$PWD/out/infer-host-check"

# 获取物理卡锁后通过 SSH 只读检查当前生效的 profile
bash ci/allspark_ci/run_infer.sh doctor
```

### Kernel Buffer 策略

正式 Test 持卡锁校验交接包并检查 chip 0 没有运行中的 `npu_worker`，随后通过 SSH 在板端执行 `infer_device_runtime.py`，读取 `/etc/config/art/async_copy_buffer_config.json`。同机 Build/Test 在下载和编译前先做 Host 检查。若 Build 成功后 Test 失败，可在相同提交和 Host 环境下使用日志中的重试命令复用原交接包。

- `ALLSPARK_INFER_KERNEL_BUFFER_MODE=apply` 为正式 Test 的默认策略。按 PyTorch Infer 的要求将所有 profile 的 `kernelbuffer_size` 设为整数 256 MiB。需要修改时保留原配置备份、属主和权限，原子替换并回读。回读失败时尝试恢复原配置并终止测试。测试成功后保留更新后的配置。
- `ALLSPARK_INFER_KERNEL_BUFFER_MODE=check` 只读检查生效的 profile，按进程名、板端环境指定的 profile、`default` 的顺序选择。可通过 `ALLSPARK_INFER_WORKER` 覆盖默认进程名 `npu_worker`，`ALLSPARK_INFER_PROFILE` 填写板端启动器设置的 `RUNTIME_ASYNC_COPY_BUFFER_CONFIG_PROFILE`。选中的值不是 256 MiB 时退出 2。`doctor` 始终使用此策略。

Test 报告的 `card_config` 包含 PCIe 节点、SSH 目标、卡号、chip、配置策略和回读结果。真机验收时检查当轮板端 `allspark_runtime.log` 有无新增 `RegisterFatBin` 或 `kernelBufferSegAllocator_ AllocMulti failed`。

## 必跑用例与报告

SIM、推理卡和 ASIC CI 自动构建、打包并运行 `tests/allspark-tests/` 下的每个 `.cpp` 测试。每个源文件应包含独立的 `main()`，可执行文件与源文件同名，去掉 `.cpp` 后缀。新增测试文件会自动进入 CI 清单。

- `test-allspark` 检查后端注册和设备初始化。
- `test-allspark-add` 跑 ADD 专项，覆盖 CPU 对照、广播、原地计算、内存重叠和非法操作数。
- `test-allspark-backend` 跑后端回归，覆盖搬运、内存池、异步执行、视图、错误处理和 Graph。可用 `test-allspark-backend --graph-only` 单独检查 Graph。默认构建验证关闭行为，构建时设置 `GGML_ALLSPARK_USE_GRAPH=ON` 后还会检查重放、工作区共享、缓存淘汰和失败处理。
- `test-allspark-mul` 和 `test-allspark-sub` 分别跑 MUL 和 SUB 专项，并与 CPU 结果对照。
- [test-allspark-div](../../tests/allspark-tests/test-allspark-div.cpp) 检查 DivTrue 和 Div 的分派、混合类型、广播、重叠输出及除零结果。
- [test-allspark-abs](../../tests/allspark-tests/test-allspark-abs.cpp) 检查 ABS 子操作、带步长的视图、原地回写及特殊值。
- [test-allspark-clamp](../../tests/allspark-tests/test-allspark-clamp.cpp) 检查区间裁剪和界值舍入。输入 NaN 按 ACLIB 语义传播。三个新增专项的有限值均按 ggml NMSE 上限 `1e-7` 验收。

ggml 原生 ADD 测试保留为手动诊断入口。

每轮 Test 在 `results/` 保留用例日志、`final-result.json` 和 `junit.xml`，推理卡另保留 `ldd` 输出。Test 前置失败会把受阻用例标为 `NOT_RUN`。全部必跑用例通过时返回 `0`，测试失败或超时返回 `1`，交接或测试环境失败返回 `2`，取消返回 `130`。推理卡运行也会检查 kernel 注册失败日志。验收逐算子真机执行时，需关联当轮设备侧 trace。

## 依赖来源与更新

`script/` 提供 Runtime、SIM 和 ACLib 的安装脚本。Ubuntu 24.04 SIM CI 每轮 Build 从配置的 `newest` URL 下载当前 Runtime，记录实收 SHA-256 并按内容归档。SIM ACLib 和 SIM v21.2 模拟器归档默认仅记录实收摘要。复用已安装的 SIM v21.2 时，安装器会按 `source.tsv` 中已记录的摘要检查 `libjarvis.so`。

依赖安装脚本使用 `GX819X`、`GX819U`、`GX819C`、`GX815P`、`GX815E` 作为芯片参数。默认 SIM 分别配置给 `GX819X`（v20）、`GX815P`（v21.2）和 `GX815E`（v21.3）。CI 的实际测试目标为 `GX815P`。

GX815P 默认使用 `ACLIB_VERSION="develop"`。Release 构建按目标下载以下 ACLib 包，Debug 构建使用 `debug/` 下的 `aclib-debug` 包。

| 目标 | 相对 `ACLIB_BASE_URL` 的路径 |
|---|---|
| SIM、Infer | `develop/aclib-dev-gx815p-ubuntu24.04-x86_64.tar.gz` |
| ASIC | `develop/aclib-dev-gx815p-ubuntu24.04-aarch64.tar.gz` |

安装脚本生成的 `allspark_env.source` 通过 `ALLSPARK_RUNTIME_ROOT` 指向包含 `output/` 的安装目录。存在 GCCL 库时，通过 `ALLSPARK_GCCL_LIB` 记录其路径。

`ALLSPARK_DEPENDENCY_CACHE_DIR` 保存按摘要归档的 SIM Runtime，并可复用模拟器和推理卡 Runtime 归档。通过 `ALLSPARK_ACLIB_TARBALL` 可指定本地 ACLib 归档，显式设置 `ALLSPARK_ACLIB_SHA256` 可固定其摘要。`ALLSPARK_RUNTIME_VERSION_FILE` 可指定另一份依赖配置，例如为 SIM v21.2 提供期望的归档摘要。

## ASIC 板端 CI

使用 `ci/allspark_ci/Jenkinsfile.asic` 创建 Pipeline from SCM 作业。Build 先在 x86-64 agent 上用 ADK 交叉编译 AArch64 测试程序。Test 再申请一块共享板，通过上位机部署到 NFS，在 GX815P A-core 原生执行。测试包携带 ACLib，Runtime、inference API 和 NXMAP 由板端 `/usr/local/lib` 提供。

### Jenkins 配置

| 变量 | 用途 |
|---|---|
| `GX815P_ASIC_AGENT` | 同时具备交叉编译环境和上位机网络访问权限的 agent 标签，默认 `linux` |
| `ALLSPARK_ASIC_TOOLCHAIN_FILE` | 预装的 AArch64 ADK CMake 工具链，需配置目标编译器和 sysroot |
| `GX815P_BOARD_POOL` | 与 PyTorch 共用的 Lockable Resources 标签，默认 `asic-37.202` |
| `GX815P_HOST_CREDENTIAL_ID` | PyTorch 上位机 Secret File 的 Jenkins 凭据 ID |
| `GX815P_BOARD_CREDENTIAL_ID` | PyTorch A-core Secret File 的 Jenkins 凭据 ID |
| `GX815P_KERNELBUFFER_POLICY` | 受管 P1A、P1B 默认 `apply`，可设为 `check` 仅检查。自定义站点默认 `check` |

作业参数 `GX815P_BOARD_SELECTION` 默认 `auto`，也可指定 `p1a` 或 `p1b`。资源名为 `<池标签>_<板卡 ID>`。Pipeline 取得锁后从资源名提取 `ALLSPARK_ASIC_BOARD`，仅在 Test 阶段绑定 `GX815P_HOST_PASSWORD_FILE` 和 `GX815P_BOARD_PASSWORD_FILE`。两份文件各含一行密码。只在受信任的 checkout 上使用板卡凭据。

默认拓扑见 [config/asic_boards.json](config/asic_boards.json)。执行节点需要 OpenSSH、SCP 和 Python `pexpect`。上位机需支持 SSH、SCP、`flock`、`cmp`、`tar`、`sha256sum`，并能访问对应 A-core。两跳 SSH 接受首次连接的主机密钥，拒绝密钥变更。A-core 需具备 Python 3.8 或更高版本、支持 JSON 输出的 `findmnt`、`sha256sum`、`ldd`、`fuser`，允许访问 NPU 和读取 `dmesg`。这与 PyTorch 使用的板端系统 Python 相同。

CI 根据主机名和设备树型号核对板卡 ID，并与 PyTorch 共用板端设备锁。上位机只续租和释放本轮持有的锁。

### NFS 部署预检

默认配置将上位机的 `/home/jenkins/nfs` 映射到 A-core 的 `/mnt_nfs`。Jenkins 只提供 SSH 别名和两端运行目录时，若两个目录相对默认根目录的路径相同，则沿用该板卡的 `nfs_source`、`mount_point` 和 `fallback_mount_point`。其他站点可在板卡配置中指定这些字段，设置 `"nfs_source": null` 则只探测现有 NFS 挂载。

获取板卡锁后，CI 优先复用同一来源的 NFS 或 NFS4 挂载。缺少挂载时，A-core 默认将 `192.168.1.100:/home/jenkins/nfs` 挂到 `/mnt_nfs`。如果该目录未挂载且非空，CI 保留原有文件，改用独立目录 `/mnt/ggml-asic-nfs`。两个目录均非空时停止部署。将 `fallback_mount_point` 设为 `null` 可禁用备用目录。

板端需安装 NFS 客户端并允许执行 `mount -t nfs -o nolock`，超时为 30 秒。CI 拒绝覆盖其他挂载、沿符号链接挂载或在其他 NFS 共享中创建挂载点。日志中的 `[ASIC] NFS verified` 显示实际挂载点、来源和运行根目录。任务结束后保留挂载供下次复用。

上位机写入随机标记，A-core 必须找到唯一匹配的共享目录并回写标记。上传前检查 NFS 执行权限和可用空间，至少需要压缩包大小、Build 记录的解压文件总大小及 128 MiB 日志余量。发布后再次校验挂载点、来源及 SHA-256。标记和制品首次不可见时，每 2 秒重试一次，最多重试 5 次。

A-core 在本轮共享目录的 `work/` 下解压、执行并清理临时文件，板端 `/tmp` 无需容纳测试包。上位机回收并校验报告后清理压缩包，保留 `results/`。回收失败时保留现场，远端执行状态不确定时保留租约并请求取消。排查时查看 `test-console.log` 和 `results/final-result.json` 中的 `remote_run`、`board_run`，可在板端运行 `findmnt -rn -t nfs,nfs4 -o TARGET,SOURCE,FSTYPE` 核实实际挂载。

受管 P1A 和 P1B 与 PyTorch 一致，默认使用 `apply`。对于 Jenkins 生成的 `out/asic-boards.json`，仅当资源名、两跳 SSH 别名、挂载点和共享目录映射均匹配受管板卡，且未指定 `dedicated` 时，才将模板中的 `check` 替换为仓库策略。`GX815P_KERNELBUFFER_POLICY=check` 始终优先。

所有 profile 的 `kernelbuffer_size` 都需为 256 MiB。`apply` 在持锁、设备空闲且库检查通过后备份原文件，原子更新并回读，写入或回读失败时恢复备份，更新成功后保留 256 MiB。原文件保存在本轮板端报告的 `kernelbuffer.before.json` 中，`final-result.json` 的 `board_preflight` 记录原值和更新列表。外部站点通过 `ALLSPARK_ASIC_CONFIG` 覆盖拓扑时，只有显式设置 `"dedicated": true` 才允许写入。仍支持旧站点的 `host_ssh`、`board_ssh`、`host_runs_root`、`board_runs_root` 和预配置 SSH 认证。可用 `expected_model` 精确校验设备树型号，也可按需设置 `profile_env`、`runtime_log` 和 `runtime_sha256`。

板端仅在执行测试程序时通过 `LD_PRELOAD` 显式加载 `runtime_lib_dir` 下的 `libruntime.so`，默认为 `/usr/local/lib/libruntime.so`。ASIC 预检保留相同的 `LD_LIBRARY_PATH`，运行 `ldd` 时不设置 `LD_PRELOAD`，避免启动检查工具时初始化 Runtime。`device-init` 在初始化后读取自身的 `/proc/self/maps`，确认只加载了指定的板端 Runtime 和本轮测试包中的 `libop.so`。实际路径保存在 `results/final-result.json` 的 `loaded_libraries` 字段中。若测试调用了缺失的符号，进程仍会失败。

板端 `ldd` 检查失败时，先查看 Jenkins 控制台或 `test-console.log`。控制器在 `results/final-result.json` 的 `ldd` 字段中保留程序名、退出码、完整输出、预加载库、动态库搜索路径及板端 ldd 和 glibc 版本，并在 `results/` 下写入 `attempt-*.ldd` 供 Jenkins 归档。版本工具不可用时，报告会保留原始依赖错误。

### 手动运行与分阶段执行

在已独占分配的板上设置 `ALLSPARK_ASIC_BOARD`、两份密码文件路径和工具链路径，执行 `bash ci/allspark_ci/run_asic.sh`。手动执行不会向 Jenkins 申请资源。Build 需要 CMake 3.24+。通过 `bash ci/allspark_ci/run.sh config --target asic` 查看选包结果。`GX815P_RUNTIME_SHA256` 和 `ALLSPARK_ACLIB_SHA256` 可固定下载包摘要。

独立 Test 需恢复 Build 的 `prepared.json`、`payload.tgz`、manifest 摘要、提交和运行 ID。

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

一键运行输出位于 `out/allspark-asic/manual.*/`。Jenkins 归档 `build.log`、`test-console.log`、`prepared.json` 及 `results/`，发布 `results/junit.xml`。SSH 中断时仍会尝试回收终态。无法确认结束时，控制端写入取消请求，在 `results/final-result.json` 记录 `remote_state=DETACHED` 和 `remote_run`，保留上位机锁。核对该目录的终态报告、板端进程和锁持有者后再处理，禁止直接抢锁。

离线回归使用 `python3 -B -m unittest discover -s ci/allspark_ci/tests`。
