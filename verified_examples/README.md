# 实际验证记录

环境：Python 3.13.5, torch 2.10.0+cpu, NetworkX 3.6.1, sklearn 1.8.0, matplotlib 3.10.8, NumPy 2.3.5.

CPU 环境；13 项 pytest 测试通过。实际运行 demo、trace、native GAT 节点分类、VGAE、R-GCN 及 R-GCN+GRU。PyG 未安装，Cora/MUTAG/PyG 对照未实际跑通。以下小规模结果只验证流程，不做性能宣称。

## node

```json
{
  "test_accuracy": 0.5555555820465088,
  "val_accuracy": 0.5,
  "best_epoch": 6,
  "parameters": 1410
}
```

## link

```json
{
  "auc": 0.6736111111111112,
  "ap": 0.6428044178044178,
  "brier": 0.24915431439876556,
  "best_epoch": 25
}
```

## agent

```json
{
  "test": {
    "auc": 0.71484375,
    "ap": 0.4550203050913248,
    "brier": 0.1694599688053131,
    "error_rate": 0.25,
    "benefit_mae": 0.039170779287815094,
    "benefit_mean": 0.0221354179084301,
    "verify_rate": 0.0,
    "policy_net_gain": 0.0,
    "verify_all_net_gain": -0.0727667585015297,
    "verify_none_net_gain": 0.0,
    "oracle_hindsight_net_gain": 0.015689875930547714,
    "error_only_net_gain": 0.0
  },
  "ood": {
    "auc": 0.5397667020148462,
    "ap": 0.3763518833831235,
    "brier": 0.26013144850730896,
    "error_rate": 0.359375,
    "benefit_mae": 0.03505964204668999,
    "benefit_mean": 0.01953125,
    "verify_rate": 0.015625,
    "policy_net_gain": -0.0003686058335006237,
    "verify_all_net_gain": -0.06519894301891327,
    "verify_none_net_gain": 0.0,
    "oracle_hindsight_net_gain": 0.010506907477974892,
    "error_only_net_gain": 0.0
  },
  "best_epoch": 3,
  "parameters": 4866
}
```

## temporal

```json
{
  "test": {
    "auc": 0.5897435897435898,
    "ap": 0.2611111111111111,
    "brier": 0.23871587216854095,
    "error_rate": 0.1875,
    "benefit_mae": 0.031730398535728455,
    "benefit_mean": 0.0,
    "verify_rate": 0.0,
    "policy_net_gain": 0.0,
    "verify_all_net_gain": -0.08982163667678833,
    "verify_none_net_gain": 0.0,
    "oracle_hindsight_net_gain": 0.0,
    "error_only_net_gain": 0.0
  },
  "ood": {
    "auc": 0.5833333333333334,
    "ap": 0.6082362082362082,
    "brier": 0.24451154470443726,
    "error_rate": 0.375,
    "benefit_mae": 0.06774107366800308,
    "benefit_mean": 0.015625,
    "verify_rate": 0.0,
    "policy_net_gain": 0.0,
    "verify_all_net_gain": -0.06743912398815155,
    "verify_none_net_gain": 0.0,
    "oracle_hindsight_net_gain": 0.00944288820028305,
    "error_only_net_gain": 0.0
  },
  "best_epoch": 1,
  "parameters": 11202
}
```

R-GCN 示例 test 预测政策没有优于不验证，OOD 微小负收益，表明 benefit 稀疏且成本较高，不能当作真实科研验证成功。完整参数与曲线在对应 result.json/learning.png。