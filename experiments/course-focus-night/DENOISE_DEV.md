# 附加开发对照：先做非局部均值去噪，再做引导滤波融合

这是 26 幅 MFI-WHU 开发照片的补充实验，与冻结后的 94 幅独立验证和外部真实拍摄实验分开。两个方法都使用相同的相对曝光估计和连续精度 GFF。区别仅在于加噪输入是否先经过逐像素非局部均值（NLM）去噪：
- **GFF + 曝光匹配**（`gff_gain_r`）：将第二幅输入换算到第一幅图的曝光尺度后直接融合。
- **NLM + GFF + 曝光匹配**（`nlm_oracle_gff_gain_r`）：使用相同的曝光匹配，并在融合前去噪。每幅图使用生成扰动时注入的标准差；曝光换算后，第二幅图的标准差除以同一增益。未注入噪声的图直接通过，因此是已知注入噪声的对照，不是部署时的盲估计。自然图像固有噪声、JPEG 误差及裁剪引起的噪声变化不在所给参数中。

逐像素 RGB NLM 按作者 2011 年论文第 2 节 的颜色距离、噪声底扣除与中心权重规则独立实现。相似度使用 3×3 RGB 片块均方差，权重为 `exp(-max(d²−2σ²,0)/(0.55σ)²)`，搜索窗口固定为 11×11（CPU 成本），补丁在边缘镜像延拓，候选中心保留在图像范围内。原作者文章还给出不同的逐块聚合实现；这里的结果只对应本实验配置。

- 原始 NLM：Buades, Coll, Morel, *A Non-Local Algorithm for Image Denoising*, CVPR 2005, [DOI](https://doi.org/10.1109/CVPR.2005.38)。
- 逐像素 RGB 实现说明：同作者，*Non-Local Means Denoising*, IPOL 2011, [DOI](https://doi.org/10.5201/ipol.2011.bcm_nlm)。

从仓库根目录执行（沿用主实验的依赖与数据下载流程）：

```sh
python -m unittest discover -s experiments/course-focus-night -p test_denoise_baseline.py
python experiments/course-focus-night/denoise_baseline.py \
  --data /path/to/multifocus_data \
  --output /path/to/new/denoise-dev --workers 1
```

`metrics.csv` 包含逐场景线性 RGB PSNR、MAE、灰度 SSIM、估计曝光增益及融合耗时；`summary.json` 包含场景等权平均 PSNR、成对分差及场景自助法 95% 区间。耗时包括去噪和实际融合，不包括共享曝光估计、图像解码和评价，不用于宣称设备端速度。
