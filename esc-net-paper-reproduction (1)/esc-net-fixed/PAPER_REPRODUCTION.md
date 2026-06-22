# 论文复现对照说明

对照论文：*Effective SAM Combination for Open-Vocabulary Semantic Segmentation*。

## 论文明确给出的设置

| 项目 | 论文设置 | 本项目 |
|---|---:|---:|
| 训练集 | COCO-Stuff，约 118k，171 类 | 相同 |
| 输入 | 336×336 | 相同 |
| ESC Block | 4 | 相同 |
| 每类候选对象 | 5 | 相同 |
| PPG | 空间 softmax、阈值、坐标 k-means | 相同 |
| Prompt | point + mask，SAM PromptEncoder | 相同 |
| SAM | 预训练 mask-decoder transformer block | 相同 |
| VLF vision | Swin 风格窗口 attention | 相同思路，使用无 shift 的 7×7 window |
| VLF language | 无位置编码的 linear transformer | 相同 |
| Decoder | bilinear + 3×3 Conv，CLIP skip | 相同 |
| Optimizer | AdamW | 相同 |
| CLIP/SAM 学习率 | 2e-6 | 相同 |
| 其他模块学习率 | 2e-4 | 相同 |
| CLIP 微调 | 仅 attention 层 | 相同 |

## 论文没有公开的细节

正文未给出 epoch、batch size、PPG 阈值 α、k-means 迭代次数、loss、学习率调度、数据增强、文本模板、SAM 型号以及随机种子。本项目采用可配置默认值：50 epoch、batch 4、α=0.005、5 次 k-means、交叉熵、水平翻转、`a photo of a {class}`、SAM ViT-B、seed 42。

SAM PromptEncoder 原生接口允许多个 point，但每个 prompt set 只有一个 mask 输入；论文同时生成 5 个 mask，却未说明如何组合后送入该接口。本项目对 5 个概率 mask 做逐像素 max，保留 5 个 point，并把合并 mask 作为 dense prompt。

此外，公式 (2) 将全部类别特征拼接后做 1×1 Conv，但评估数据集类别数会从 20 变化到 847，正文没有解释如何让该卷积支持动态类别数。本项目使用逐类 SAM 处理后求均值再做共享投影，这是保持开放词汇输入的明确实现选择。
