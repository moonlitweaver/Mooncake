# Classic AscendDirect 跨提交攒批：A3 测试分支

本分支的实现基于官方提交 `7472d4eafd1d9d10fd0c73d67c1530576a4b3892`。
它已包含 #6176 的描述符合并和 #4985 的目标 engine 路由/线程池改动。
攒批直接接入 Classic AscendDirect 源码，不需要旧 extension overlay；TENT 不受这些开关控制。

## 拉取和编译

```bash
git clone -b codex/ascend-timed-batching-20261215 \
  https://github.com/moonlitweaver/Mooncake.git Mooncake-ascend-batching
cd Mooncake-ascend-batching
```

先加载 A3 已有的 CANN 环境。保留你原来的 Ascend 编译选项，在独立 build 目录构建。
以下示例不执行安装，不覆盖现有部署：

```bash
cmake -S . -B build-ascend-batching -DCMAKE_BUILD_TYPE=Release \
  -DUSE_ASCEND_DIRECT=ON -DUSE_CUDA=OFF -DUSE_TENT=OFF \
  -DBUILD_UNIT_TESTS=ON -DBUILD_BENCHMARK=ON
cmake --build build-ascend-batching --target transfer_engine engine \
  timed_slice_batcher_test config_test ascend_direct_transport_test tebench -j8
ctest --test-dir build-ascend-batching --output-on-failure \
  -R '^(timed_slice_batcher_test|config_test|ascend_direct_transport_test)$'
```

本地组件要一起重编，避免变更后的 GlobalConfig 与旧 native 库混用。
Python 基准使用 A3 已有的隔离 wheel/venv 构建方式；运行前核对
`mooncake.engine.__file__`、实际加载的 `libtransfer_engine`、CANN/HIXL 路径和哈希。
完整 SDK 下的构建和测试尚未在本地完成，必须先在 A3 验证，再计时。

## 功能开关

在真正拥有 TE 的进程启动前设置；standalone 场景可能要设置在 RealClient/server。
不需要在两组对照之间重新编译，但需要重启该进程，确保配置重新读取。

| 环境变量 | 默认值 | 有效范围 |
| --- | --- | --- |
| `MC_ASCEND_BATCHING` | `0`（关闭） | `0/1/false/true` |
| `MC_ASCEND_BATCH_DELAY_US` | `50` | `0`–`1000000` 微秒 |
| `MC_ASCEND_BATCH_MAX_SLICES` | `256` | `1`–`1048576` |
| `MC_ASCEND_BATCH_MAX_BYTES` | `16777216` | `1`–`1099511627776` 字节 |
| `MC_ASCEND_BATCH_MAX_PENDING_SLICES` | `8192` | `1`–`1048576` |

```bash
# 关闭对照
export MC_ASCEND_BATCHING=0

# 开启示例
export MC_ASCEND_BATCHING=1
export MC_ASCEND_BATCH_DELAY_US=10
```

默认关闭时保留原 dispatcher，不创建攒批线程/队列。开启后按 local engine、目标 segment、
READ/WRITE 分组，保留组内入队顺序，复用原有地址合并；没有新增 HIXL 地址排序。
数量/字节阈值、队列满或首项等待窗口到期触发出队。等待窗口不是端到端延时上限，
pending 上限也不限制已经交给原线程池的工作。不同 TE 不共享队列。

## 真实 payload 对照

从仓库根目录运行。先用同一 candidate build 比较关闭/开启，再与固定官方基线比较默认路径。
脚本需要 A3 现有 `torch`、`torch_npu` 和本分支构建的 `mooncake.engine`。
将示例 IP 和设备替换为实际可达地址/设备；两组的拓扑、依赖和配置须一致。

```bash
# 终端一：Host target，关联设备 1，保持运行。
MC_ASCEND_BATCHING=0 python tools/ascend_batching/batching_bench.py target \
  --local-server-name 10.0.0.1:0 --device 1 --memory host --output target.json

# 终端二：HBM client，使用同一 TE 的 1/4 个并发线程。
# 输出目录必须是新的；每个配置都会启动独立 client 进程。
python tools/ascend_batching/run_matrix.py --target-info "$PWD/target.json" \
  --local-server-name 10.0.0.1:0 --device 0 --memory npu \
  --threads 1,4 --batches 1,8,64 --delays 0,10,50 --rounds 5 \
  --iterations 200 --output results-ascend-batching
```

矩阵按轮次交替 off/on 和 on/off。保存全部 JSON 样本、日志、错误及反向结果，
比较吞吐、API 均值/P95/P99。脚本逐字节检查 payload 和本地 guard，WRITE 在计时外读回。
它是 Classic TE 的合成真实数据传输基准，不是 Store RPC、模型 TP 或 SHMEM/standalone 证据。
`ascend_descriptor_bench.py` 只复用旧 extension 的 buffer/target 辅助函数，不运行旧 control/merged 流程。

短诊断可设置 `GLOG_vmodule=slice_dispatcher=1 GLOG_logtostderr=1`：如果每次输入 8 个
slice，而日志出现大于 8 的 delivered group，说明跨提交汇集命中。正式计时关闭 VLOG。
单线程、大批次或低负载可能退化；跨 BatchID 的完成处理沿用上游逐项回退，其额外开销也需测量。

继续用 A3 现有真实 KV/Store、2P/8P standalone、SHMEM 开关脚本复测；不把本基准结果
直接解释为 SGLang/vLLM 端到端收益。固定官方基线可以另外建 worktree：

```bash
git worktree add --detach ../Mooncake-ascend-baseline \
  7472d4eafd1d9d10fd0c73d67c1530576a4b3892
```

## 已验证与待验证

- 8 项 CPU 队列测试通过，重复 30 轮；队列 ASan/UBSan 通过。
- 2 项配置测试通过，使用实际候选 config.cpp 和真实新测试。
- 4 项 adapter CPU 提取测试通过：实际新包装器/factory、真实 Transport 完成计数，
  ACL 仅提供未调用的类型/函数声明；这不是完整 CANN 编译。
- 4 项 benchmark CPU fixture 通过；不能把其时间当作 NPU 性能。
- 补丁应用及逐文件哈希检查、变更行 clang-format 20、文档 HTML 构建通过。
- Windows 完整 pre-commit 的 C++ hook 受 `/bin/bash` 路径限制，已单独验证 C++ 格式；
  CMake hook 重排的一处基线旧缩进没有纳入改动。其余适用通用检查/codespell 通过。
- **待完成**：完整 CANN 构建、A3 真机正确性/性能、完整 Linux 检查、真实 KV/模型复测。

这是用户明确要求上传、供另一台机器拉取的实验分支；尚未向上游创建 PR。
Codex 协助实现、测试、脚本、文档与提交。没有代替人工 DCO 签名，也不声称人工已逐行审阅。
