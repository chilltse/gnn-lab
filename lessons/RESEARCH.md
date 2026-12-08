# Agent 信息可靠性实验：假设、数据、指标与下一步

## 实验定义

每个 episode 是一个合成信息依赖 DAG。源节点不依赖其他节点；后续节点可消费/检查先前的 claim。给定 base risk b_i、依赖集合 P_i、独立 U_i~Uniform(0,1)：

```
risk_i = clip(b_i + sum(0.38 * error_j for consumes)
                    + sum(-0.20*(1-error_j)+0.12*error_j for checks), .02, .95)
error_i = 1[U_i < risk_i]
```

这是人为规定、单调的结构因果模型（SCM），并非对真实 LLM 传播规律的估计。检查节点为错也会增加风险；修正只能降低错误，不模拟 over-correction。目标 `F=error_terminal`，不是真实故障修复成功率。

一个 episode 随机选一个当前时刻 t（不是每个节点都生成样本），特征为带噪的 base 风险代理、置信度代理、检查角色、时间和成本。预测器从未看到真实 error、未来图、未来观测、终点标签或反事实 label。固定前缀真实噪声，保持已经采样的未来拓扑固定，重复抽样未来随机数；对每个未来样本使用相同噪声分别执行 factual 和 do(error_t=0)，得到

`B = mean(F_before - F_after)`。

这是条件于固定 episode 潜在状态和未来拓扑的 Monte Carlo oracle correction 效果，不是从观测数据识别因果关系的证明。模型预测的是基于 prefix 的统计期望，未来图不确定。真实 verifier 不是 oracle，需要另外建模，且反事实 replay 应有环境快照或可重复性保证。成本 `C` 是人为的归一化效用成本。当前仅单节点单次决策，不解决多节点交互或长期 RL。

## 划分与指标

独立 episode seeds：train seed+10000、validation +20000、test +30000、OOD +40000。OOD 加大图规模、检查角色比例、base risk 分布；不是跨 LLM/任务的真实域外测试。每个 seed 中 ablation 数据和标签相同。默认 seed 间彼此独立（使用常规小整数 seed；不建议使用相差正好 10000 的 seed 组）。训练 loss=BCE + impact_weight*MSE，验证选最佳 loss checkpoint。

- Error AUROC/AP：区分当前错误；单类时记录 null，不伪造分数。
- Brier：概率平方误差，不足以单独说明校准；后续添加 reliability diagram/ECE。
- Benefit MAE：预测干预效用误差。标签通常大量为 0，必须与预测 0 的 MAE（此处等于 benefit_mean）比较。
- Policy net gain：平均 `(B-C)*1[pred_B>C]`；和 verify-all、verify-none、error-only 阈值 0.5 比较。Oracle hindsight 为这个有限重复标签上的上界，非部署指标；不是实际生产收益。
- 单节点即时决策；稀疏干预收益可能导致永不验证；增加合理的模拟场景、repeats、sample count 与 baseline，而不是挑 seed。

## 逐渐升级到真实 Agent

1. 统一记录 `episode_id,event_id,timestamp,actor_id,input_ids,output_ids,tool_call_id`，区分 execution visibility 和实际 semantic use。
2. 将 claim 与 evidence 结构化，并保留原文引用和出处。一个事件可包含多个 claim；人工标注小样本评估边质量。事实与推理区分，不把 LLM 自报引用当真实因果。
3. 先建立 gold graph、估计 graph、时间 graph 三组；验证图的价值是否超过特征或序列模型。补充随机/规则 baseline、参数匹配和跨任务评估。
4. 使用可重放的 AIOps sandbox / benchmark，冻结工具响应及环境初态，替换特定信息、重新运行下游 LLM，多次采样，评估正确性、任务完成度、误纠正、token/延迟、人类时间。避免在实际生产环境注入故障。
5. 将 `Sample` 改成来自真实 trace 的 prefix。用真实 evidence 文本 embedding 替换风险 proxy；按 train split 拟合预处理；预测和干预必须只使用 t 时刻可见的证据。
6. 研究 directed relation-aware graph、heterogeneous node types、temporal memory、counterfactual effect estimation。再研究 budgeted verification / intervention ranking，比较简单 greedy 与 bandit/RL。

## 不应该声称的事情

本仓库不是 AFANet、EIB-Learner、GraphTracer 或 Eadro 的复现，不提供论文级结果，不证实 GNN 比 LLM 或 Transformer 更优，也没有实测真实 LLM token cost。当前图构造使用 simulator ground-truth dependencies，实际研究最难的是估计这些边；需要在错误图与真实图之间验证鲁棒性。
