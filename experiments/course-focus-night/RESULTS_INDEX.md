# 多焦点图像融合：实测结果索引

这组结果比较两幅已配准、对焦位置不同的输入，输出采用第一幅的曝光尺度。MFI-WHU 提供从自然照片生成的互补散焦输入和全清晰参考。26 个开发场景负责选方案；94 个留出场景负责主比较。

## 阅读顺序

1. [配置冻结记录](results/development-freeze.json)和[主测试协议](results/test-protocol.json)：数据划分、九种扰动、代码版本和随机种子。
2. [主测试结果表](results/test-means.csv)：94 个场景、9 种条件、18 个版本，共 15,228 次测量。[同预处理配对差](results/main-key-results.json)以场景为单位重抽样。
3. [同一曝光前处理下的传统基线](results/matched-summary.json)、[第二个噪声种子](results/test-seed-2/summary.json)与[盲去噪对照](results/denoise-holdout/summary.json)。两个噪声种子是同一批场景的复测，不当作多出 94 个独立样本。
4. [补充组合方案的九条件检查](results/hybrid-full-control-v2/summary.json)：在盲 NLM+GFF 里加入高亮裁剪通道修复。保留原主测试不动，作为后续研究。
5. 开发探索：[温和曝光变化](results/hybrid-gain-sweep/summary.json)、[信号相关噪声模拟](results/hybrid-sensor-noise-dev/summary.json)、[单线程 CPU 分组计时](results/hybrid-cpu-timing/summary.json)。这些与主测试的受控条件分开解释。

## 可以从这些实验得出什么

- 曝光归一化本身解释了较大部分收益。给 GFF 同一归一化后，四种曝光条件的平均 PSNR 为 29.88 dB，冻结方法为 31.39 dB。
- 主方法在一些无明显曝光变化或裁剪的条件下不占优。第二张强噪时，估计噪声后先 NLM 去噪再 GFF 的对照为 31.73 dB，主方法为 30.33 dB。
- 在同一个盲去噪 GFF 里，亮部裁剪修复使偏亮和偏亮加噪分别提高 2.61 和 2.09 dB。两种偏暗条件不触发修复；五种没有人为曝光变化的条件下，平均变化不超过 0.03 dB。
- 在六组单线程分组计时里，组合管线耗时约为原主方法的 3.7–7.8 倍；主要代价来自新增去噪搜索。具体尺寸、计时窗口与分组见协议。

运行说明见 [README](README.md)。分组统计和配置留在仓库；完整逐场景记录随用户收到的复现包一起核验保存。第三方原始图片不存进仓库。

- [小幅曝光差异复核](results/mild-gain-audit/README.md)：24 张独立照片构造散焦对，对比自动估计、分块门控和已知曝光比。
- [干净运行目录](../../release/README.md)：可运行代码、自制测试图的生成步骤和 CVPR LaTeX 源码。

## 额外核查

- [复现与打包验收](DELIVERY_REPRO_CHECK.md)：结果校验、独立编译和代码运行记录。
- [成图质量和选源正确率](results/kodak24-transfer/paired-bootstrap.md)：同一批 24 张合成散焦照片上的配对复算。
- [整像素位移](results/registration-stress/README.md)：固定后端，比较未对齐、估计对齐与已知位移。
- [局部亮度变化](results/local-exposure-residual/README.md)：全局比例、局部估计和预设正确比例；渐变阴影与亮度边界分别汇报。
- [输入顺序和曝光尺度](PAIR_USAGE.md)：已知同曝光的换序检查和自有图像运行说明。
