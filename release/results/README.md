# 发布包中的原实验结果

下列文件是固定原始实验记录的汇总，不是合成演示的输出。

- development-means.csv：26 个开发场景的分组均值。
- development-freeze.json：冻结的配置、候选和选型口径。
- test-means.csv：94 个留出场景、九种输入条件、18 个算法及消融配置的平均指标。
- matched-summary.json：统一曝光估计后的传统基线与冻结方法的配对统计。
- denoise-and-repair-summary.json：盲去噪与裁剪修正组合的补充对照。
- main-key-results.json：主要比较的场景级差值、区间和胜负数。
- selection-probe.json：受控方差估计诊断。

指标不跨数据集或实验设定直接合并。实拍 MFFW 没有用于计算有参考的 PSNR。
