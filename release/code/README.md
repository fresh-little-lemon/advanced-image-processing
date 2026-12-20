# 多焦点图像融合代码

## 运行环境

使用 Python 3.12，依赖版本列在本目录的 requirements.txt。依赖已安装后，下面的测试和算法运行不访问网络、不需要仓库其他目录。每条示例命令都从 code 目录运行。

首次使用且尚未安装这些依赖时：

    python -m pip install -r requirements.txt

## 用包内生成的测试图验证

    python generate_demo.py demo_images
    python fuse_pair.py demo_images/near-focus.png demo_images/far-focus.png fused.png --gain 1
    python -m unittest discover -v

两幅输入和全清晰参考都是程序生成的。打开 fused.png，可同时看到左侧竖线和右侧横线。示例输入不是论文使用的实拍原图。

## 离线比较五种方法

    python benchmark.py --split demo --output demo_results --workers 1 --methods sml_gain_r pyramid_gain_r gff_gain_r nlm_blind_gff_gain_r r111

默认使用包内生成的一个场景，跑九种条件。demo_results 内有输入图、清单、metrics.csv 和 protocol.json。这个演示是运行检查，不是论文的 94 场景实验。输出目录必须尚未存在。

## 使用自己的图像

    python fuse_pair.py near.png far.png fused.png

输入应为配准、同尺寸的 sRGB PNG 或 JPEG。第一张图是输出的曝光参考；曝光已知相同才传入 --gain 1，否则由算法估算或传入已知倍率。把 --method hybrid 加到命令末尾可运行补充实验的先去噪再融合方案。输出不会覆盖已有文件。

## 在论文原始数据上重跑

    python benchmark.py --split test --data local_data --output test_results --workers 4

dev、test 和 external 分别对应 26 个开发场景、94 个留出场景和 13 个实拍图对。请将已有的原图放在自己选择的本地输入目录；--data 接收该目录。程序会按本目录 manifests 中的文件名和 SHA-256 校验，缺图或图不一致时在启动实验前报错，不会自行下载。从发布包的根目录可运行 python code/fetch_data.py --dataset all --data-root local_data 下载并校验论文输入。分数据集下载、手工下载和目录格式见发布包的 DATASETS.md。
