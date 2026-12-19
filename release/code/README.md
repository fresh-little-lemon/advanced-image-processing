# 多焦点图像融合：运行说明

## 运行环境

Python 3.12。进入本目录后安装 NumPy、SciPy 和 Pillow：

```sh
python -m pip install -r requirements.txt
```

## 生成测试图并验证

```sh
python generate_demo.py test_images
python fuse_pair.py test_images/near-focus.png test_images/far-focus.png fused.png --gain 1
```

打开 `fused.png`：左边的竖线和右边的横线应同时清楚。两张输入和全清晰参考都是程序合成的，在不下载基准数据的情况下验证输入、融合和输出。它们不是论文实验中的照片。

默认运行论文方法：拉普拉斯软选择加曝光、噪声和饱和处理。若要试用补充实验中的非局部均值去噪与引导滤波组合，在命令末尾加 `--method hybrid` 并换一个输出文件名。

## 使用自己的图像

- 两幅图需事先配准，具有同样的尺寸。输入使用 sRGB PNG 或 JPEG。
- 输出使用第一张图的曝光尺度。只有两幅输入曝光已知相同时才使用 `--gain 1`；其余情况省略，或提供已知的第二张和第一张曝光比例。
- 若一张已过曝，且另一张保留所需的高光细节，优先把后一张用作第一幅输入。
- 输出为新的 PNG，程序不会覆盖文件。

用于论文整体评测的脚本、固定数据清单、逐场景结果和消融见 [实验目录](../../experiments/course-focus-night/RESULTS_INDEX.md)。
