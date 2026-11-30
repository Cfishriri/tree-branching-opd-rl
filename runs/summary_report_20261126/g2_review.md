# 已完成 G1/G2 原始数据复算

范围：冻结 14B，G1 200 题与 G2 128 题；只读复算，无模型调用。

G1 正确 156/200；G2 正确 98/128。
G2 38/256 节点混合，题级 cluster bootstrap 95% 区间 [10.16%, 19.92%]。
每题混合节点数 0/1/2 分布：{0: 97, 1: 24, 2: 7}。
节点四次分支成功数 0/1/2/3/4 分布：{0: 44, 1: 8, 2: 9, 3: 21, 4: 174}。

两个已采节点内：随机选一的混合率 14.84%；观测标签 oracle 24.22%，多 9.375 个百分点。
该 oracle 仅覆盖两点且使用同一批含噪结果选与评，不能代表全候选理想上限，也不是可部署评分器效果。

格式/截断敏感性：{"invalid": {"affected_nodes": 5, "affected_mixed": 2, "clean_mixed": 36, "original_denominator": 256, "conservative_rate_original_denominator": 0.140625, "clean_only_rate": 0.14342629482071714}, "truncated": {"affected_nodes": 3, "affected_mixed": 0, "clean_mixed": 38, "original_denominator": 256, "conservative_rate_original_denominator": 0.1484375, "clean_only_rate": 0.15019762845849802}, "invalid_or_truncated": {"affected_nodes": 5, "affected_mixed": 2, "clean_mixed": 36, "original_denominator": 256, "conservative_rate_original_denominator": 0.140625, "clean_only_rate": 0.14342629482071714}}

精确 Token：主链 86373 + 分支 359879 = 446252。

深度与题型的探索统计见 g2_review.json；不作选择器因果比较。
