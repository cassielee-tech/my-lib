# AllGatherV / Reduce 零拷贝 — 实验与排障脚本

配套需求 AR20261029516478（分支 `feature/zero-copy-agv-reduce`），STC 台账见《05-STC.xlsx》。

## 脚本清单

| 脚本 / 文件 | 用途 | 对应报告或场景 |
| --- | --- | --- |
| `run_agv_reduce_npu_test.sh` | AllGatherV / Reduce 零拷贝 NPU 真机用例（STC `NPU_AGV_SYM_001` / `NPU_RED_SYM_001~002`） | [AGV + AIV 对称内存真机复现](../reports/exp-report-agv-aiv-on-device-repro_20261207.md) |
| `run_reduce_sym_15p.sh` | 15P（2 节点 8+7）Reduce 对称内存复现（qrun） | [Reduce 15P 对称内存真机复现](../reports/exp-report-reduce-symmetric-memory-15p-on-device-repro_20261207.md) |
| `run_reduce_root7_16p.sh` | 16P（2 节点 ×8）Reduce root=7 对称内存复现（qrun） | [Reduce 16P root=7 对称内存复现](../reports/exp-report-reduce16p-root7-symmetric-memory-repro_20261207.md) |
| `run_reduce_root7_16p_920.sh` + `run_hccl_test_920.sh` | 用 CANN 9.2.0 toolkit 搭配 9.3.0 分支代码的 16P root=7 enable 日志验证 | [Reduce 16P root=7 enable 日志验证](../reports/exp-report-reduce16p-root7-enable-log-verify_20261209.md) |
| `diag_sym.sh` | 对称内存（零拷贝）使能排查，只读聚合关键日志 | 日志定界 |
| `find_hccl_symlog.sh` | 按类别汇总 HCCL 对称内存日志，重复消息自动合并计数 | 日志检索 |
| `scan_reduce_symlog.sh` | 扫描 Reduce 对称内存选路/使能日志（可选 `HCCL_DEBUG_CONFIG=ALG`） | 选路复核 |
| `collect_c102.sh` | 从单用例目录采集 Checker ErrorCode 102 定位信息 | Checker 排障 |
| `collect_c102_db.sh` | 从 `data/*.db` + `run/device-N` 日志提取 ErrorCode 102 定位信息 | Checker 排障 |
| `hostfile_15p` / `topology-15p.yaml` | qrun 15P 拓扑与节点清单 | 15P 复现 |

## 快速上手

```bash
# 真机用例（在目标 NPU 节点执行）
bash run_agv_reduce_npu_test.sh -r /path/to/hccl

# qrun 复现（在 master 节点提交；节点与拓扑按报告中的命令替换）
qrun run --topology topology-15p.yaml -- ... bash run_reduce_sym_15p.sh

# 对称内存日志定界
bash diag_sym.sh /path/to/plog
bash find_hccl_symlog.sh /path/to/logs
```

## 原始证据

`reports/artifacts_20261207_root7_16p/` 与 `reports/artifacts_20261209_enable_log_verify/` 保存了对应实验的原始日志/产物；报告正文中标注了各自对应的目录与结论。
