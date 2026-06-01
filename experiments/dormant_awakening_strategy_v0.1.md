# A股低迷后放量唤醒选股策略 v0.1（开发说明）

> **可执行参数以 `experiments/mom_dormant_awakening.yaml` 为准**（勿在代码里写死阈值）。

## 策略链路

```text
基础过滤 → 沉睡结构(低换手/横盘/量缩) → 放量唤醒(换手≥3%/量比/成交额)
         → 技术确认(MA20/突破) → 基本面/题材/机构(加分) → 风险扣分 → 强信号/观察/剔除
```

## 与 Quant Lab 训练的关系

| 模块 | 作用 |
|------|------|
| `quantlab/dormant_awakening_features.py` | 每个交易日计算 `aw_*` 特征 + `aw_rule_score`（无未来函数） |
| `quantlab/feature_agent.py` | 通用技术因子 |
| 行业同步特征 | `sector_*` / `rel_ret_*` |
| `label_agent` | `target_rank_10`（全池）、`target_rank_10_sector`（行业内）、`target_awakening_rank`（对齐唤醒） |
| `registry.build_scores_table` | 输出 `awakening_score`，并按 yaml 融合 ML 分 |
| `mom_strategy.py` | Space 勾选「个人选股经验」时实时打分（与训练规则同构） |

## 训练命令示例

```bash
# 大池（约 187 只静态 + 可换大池动态合并 API 强势板块）
python scripts/publish_to_space.py --pool 大池 --max-symbols 200 --train-patchtst

# 强调唤醒标签 + 新兴行业 API 补充
python scripts/publish_to_space.py --ignore-yaml --pool 大池动态 --max-symbols 200 --train-patchtst

# 使用自选 3～8 只时：仍用全池训练；Space 池内读 latest_scores.csv，池外走 online_scoring
```

## Top Stocks API

- Space：[hujka/a-share-top-stocks-api](https://huggingface.co/spaces/hujka/a-share-top-stocks-api)
- 预设 **`大池动态`**：`top_sector_count≤20`，合并近期强势板块成分 + 静态大池

## 待接入数据（v0.2）

- ST/停牌/市值硬过滤（需基础信息表）
- PE、营收/利润同比（财报接口）
- 基金/机构持仓变动（年报季报）
- 主力资金/北向资金/题材热度（资金流与概念接口）
- 筹码/被套率（若后续找到稳定数据源，作为风险解释，不作为第一版硬过滤）

当前版本用规则分占位 `valuation_fundamental` / `institution_fund_holding`，不剔除仅降权。

## v0.2 研究任务清单

附件里的完整策略逻辑已经拆成以下可实现任务：

| 任务 | 目标 |
| --- | --- |
| 基础过滤 | 剔除 ST、退市风险、新股、停牌过多、成交额极低标的 |
| 市值过滤 | 偏向 20–300 亿流通市值，同时保留流动性底线 |
| 沉睡期识别 | 60/120 日低换手、价格区间收窄、量能萎缩 |
| 唤醒触发 | 换手 ≥3%、量比 20/60 日放大、成交额 ≥3–5 亿 |
| 技术确认 | 站上 MA20、MA20 走平向上、突破 60 日平台 |
| 估值/基本面 | PE 30/40/60 分层，营收/利润同比作为加分或风险说明 |
| 题材/板块 | 行业/概念强度、个股强于板块，热门题材可放宽估值但不放宽成交额 |
| 机构/基金 | 基金新进、增持、机构持仓增加作为辅助加分 |
| 风险扣分 | 5/20 日涨幅过热、高换手、放量收阴、跌破 MA20、成交额不足 |
| 回测交易规则 | 突破型入场、回踩型入场、不追高、7% 止损、时间止损 |

第一版已经覆盖“沉睡结构、唤醒触发、技术确认、风险扣分”。第二版重点补“基础信息、估值/基本面、机构/基金、题材热度、资金流”。
