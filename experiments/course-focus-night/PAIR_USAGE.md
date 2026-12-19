# 如何融合一对已经配准的图像

在代码目录中运行（两幅输入应为 sRGB PNG 或 JPEG，程序在线性 RGB 中处理）：

```sh
python experiments/course-focus-night/fuse_hybrid_pair.py first.png second.png fused.png
```

输出采用第一幅图的曝光尺度；默认从输入估计第二幅与第一幅的曝光比。如果已知两幅具有相同的有效曝光尺度，可用：

```sh
python experiments/course-focus-night/fuse_hybrid_pair.py first.png second.png fused.png --gain 1
```

实际曝光不同时不要强制等曝光。默认的搜索窗口是 11×11；`--radius 3` 改成 7×7，适合算力受限但能接受轻微质量损失的情形。输出 PNG 不覆盖同名文件。

## 为什么提供固定曝光选项

在 26 个 MFI-WHU 开发场景中选用四种真实增益都为 1 的条件，交换两张输入并重跑。在固定增益为 1 时，GFF、主论文方法及去噪和亮区修复的组合方法的像素输出在数值误差内相同。相反，自动方式在原始输入的 3/26 场景与单张强噪的 7/26 场景估出了非单位增益。以快速组合为例，单张强噪下交换引起的平均绝对差是 0.00327；按估计比值换回同一曝光尺度后是 0.000060。这个对照主要说明曝光估计的影响；它不把真实曝光不同的有序输入当作必须等价，也不把输出像素差当作焦点选源正确率。

入口的默认运算与已测参考实现逐像素相同；见单元测试。 [实测交换记录](results/source-swap-audit/summary.json)。
