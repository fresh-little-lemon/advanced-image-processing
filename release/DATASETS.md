# 数据集、划分与复现范围

| 数据 | 用途 | 数量与参考 | 发布包提供的内容 |
| --- | --- | --- | --- |
| 自制合成演示 | 验证安装、输入、融合与输出 | 1 对互补散焦输入、1 张全清晰参考；可重复生成 | 生成程序、可离线执行的五方法对照 |
| MFI-WHU | 参数开发及论文定量比较 | 26 个开发场景、94 个独立留出场景；每个场景有两张互补散焦输入和一张全清晰参考 | 固定文件名、SHA-256、开发和留出结果表 |
| MFFW | 实拍定性展示与扰动稳定性评估 | 本项目选取公开快照中的 13 个已配准图对；这批输入没有随评估使用的全清晰参考 | 图对编号和 SHA-256 清单 |

MFI-WHU 的源场景来自自然照片，数据集提供合成的互补散焦输入。论文中的亮度倍率和高斯噪声是后续控制变量。“原始”条件仅表示未在数据集输入上再施加额外扰动。MFFW 图对则是有真实散焦的照片。对无全清晰参考的实拍图，扰动稳定性以同一方法前后输出的平均绝对差衡量，不用于计算有参考的 PSNR。

## 原图输入的本地目录格式

自制演示不需要任何外部数据。两组论文照片的逐张再分发许可未得到确认，因此公开发布包不附原始照片；它包含的是固定清单、运行代码及已测结果。要重跑论文的照片实验，需另外持有有权使用的原始图像字节。运行命令的 --data 指向以下树的根目录，不指向仓库的其他部分：

    local_data/
      MFI-WHU/MFI-WHU/source_1/1.jpg
      MFI-WHU/MFI-WHU/source_2/1.jpg
      MFI-WHU/MFI-WHU/full_clear/1.jpg
      MFFW2/01/mffw_01_A.jpg
      MFFW2/01/mffw_01_B.jpg

上面只是路径示例；实际场景、编号和校验值以 code/manifests 下的 validation_v1.json、test_v1.json 和 external_test_v1.json 为准。不要用自行另找的图片替换同名原图。所有代码在缺原图时都支持用自制演示验证，不会向外部位置跳转或下载。

## 数据引用和版本

- H. Zhang, Z. Le, Z. Shao, H. Xu, and J. Ma, “MFF-GAN: An Unsupervised Generative Adversarial Network with Adaptive and Gradient Joint Constraints for Multi-Focus Image Fusion,” Information Fusion, vol. 66, pp. 40–53, 2021. DOI: 10.1016/j.inffus.2020.08.022。数据发布版本：6071f2909f5563ccb9bcd71317f5102eefe13e6f。
- S. Xu, X. Wei, C. Zhang, J. Liu, and J. Zhang, “MFFW: A New Dataset for Multi-focus Image Fusion,” arXiv:2002.04780, 2020。所用原图取自公开评测快照 f0f0e0725e7d82fe91aa30eb6296d8241d26e4c9。
