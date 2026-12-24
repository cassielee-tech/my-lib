# 问题修复｜AICPU 对称内存 costmodel 适配

> 返回：[问题修复](../index.md) · [实战复盘](/reviews/) ｜ 状态：适配方案、验证与 Checker 复现已归档

本需求处理 AICPU 对称内存场景下 cost model 的 savedB 扣减与零拷贝验证。

| 材料 | 说明 |
| --- | --- |
| [适配方案](aicpu-symmetric-memory-costmodel-analysis.md) | savedB 扣减、门禁与代价模型适配方案 |
| [验证报告](verification-report.md) | CheckerL2 与真机验证结果、遗留风险 |
| [Checker 复现结论（00031）](00031-checker-repro-conclusion-20261210.md) | 00031 用例的 Checker 复现结论 |
| [各算子对称内存开启条件](per-operator-symmetric-memory-conditions.md) | 各算子对称内存最终生效条件汇总 |
