# 个人探索

> 返回：[工作总结](../index.md) · [首页](../../index.md)

记录学习和工作中值得追问的问题，用具体例子检验直觉，弄清结论在什么条件下成立。

## 01｜[通信比计算短，就不再是瓶颈了吗？](01-communication-computation-overlap.md)

反向计算用 100 ms，AllReduce 只用 80 ms，为什么更新前还要等 30 ms？沿着两条时间线，看通信耗时、通信暴露时间和训练 Step Time 之间的关系。
