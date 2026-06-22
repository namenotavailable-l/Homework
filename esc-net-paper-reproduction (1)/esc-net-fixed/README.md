# ESC-Net 课程复现版

本项目根据论文 *Effective SAM Combination for Open-Vocabulary Semantic Segmentation* 实现 ESC-Net：CLIP 生成像素-文本相关图，PPG 从相关图产生每类 point/mask，SAM decoder block 聚合空间信息，VLF 进一步执行视觉和语言融合，最后由 U-Net 风格 decoder 输出语义分割图。

## 最快跑通

Linux/macOS、Python 3.10/3.11：

```bash
unzip esc-net-paper-reproduction.zip
cd esc-net-fixed
bash scripts/run.sh smoke
```

这一个命令会：

1. 创建 `.venv`；
2. 安装固定版本的 CLIP、SAM 和项目依赖；
3. 下载官方 SAM ViT-B 与 CLIP ViT-B/16 权重；
4. 用随机图像和 3 个真实文本类别运行完整 forward；
5. 检查输出是否为 `[1, 3, 336, 336]` 且没有 NaN/Inf。

`smoke` 使用 1 个 ESC Block 以便快速检查环境。验证论文规定的 4 个 Block：

```bash
bash scripts/run.sh smoke-full
```

> 首次运行会下载约数百 MB 权重并安装 PyTorch。CPU 能做 smoke，但会很慢；训练需要 NVIDIA GPU。

若学校/公司网络禁止终端访问 GitHub，依赖安装会明确停止；请切换可访问 GitHub 的网络或配置代理后重新执行同一命令。脚本会检查实际模块是否安装完成，不会把半安装的 `.venv` 误判为成功。

## 正式训练

论文使用 4 张 NVIDIA RTX A6000，在 COCO-Stuff 118k/171 类上训练。先准备：

### 自动下载

脚本使用数据集官方地址、支持断点续传，并在解压后检查图像/标注数量：

```bash
bash scripts/run.sh data coco-stuff  # 训练集，体积最大
bash scripts/run.sh data ade20k      # 默认 A-150 评估集
bash scripts/run.sh data voc         # PAS-20b 评估集
bash scripts/run.sh data all         # 依次下载以上三套
```

默认保存到 `./data`，下载压缩包缓存在 `data/.downloads`。全部数据和缓存需要数十 GB 空间；确认解压成功后可以手工删除 `.downloads`。也可以指定其他根目录：

```bash
bash scripts/run.sh data coco-stuff /mnt/datasets
```

此时还需把 YAML 中的 `root_dir` 改为对应路径。PASCAL Context 标注涉及单独许可和 `.mat`→连续 PC-59 mask 预处理，脚本不会从非官方镜像下载。

### 手工准备后的目录

```text
data/coco_stuff/
├── images/
│   ├── train2017/*.jpg
│   └── val2017/*.jpg
└── annotations/
    ├── train2017/*.png
    └── val2017/*.png
```

图像与标注的文件 stem 必须一致。项目内置 `classes/coco_stuff_id_map.json`，把标准稀疏 category id 转成连续 `0..170`，0/255 设为 ignore。若你的 PNG 已经是连续标签，把 `label_map_file` 改为 `null`。

一键检查数据并训练：

```bash
bash scripts/run.sh train
```

主要输出：

- `checkpoints/best_model.pth`：真实验证 mIoU 最佳模型；
- `checkpoints/last_model.pth`：最后一个 epoch；
- `checkpoints/metrics_history.json`：loss/mIoU；
- `checkpoints/train_output.log`：日志。

默认参数来自论文公开设置：336×336、4 个 ESC Block、每类 5 个对象、AdamW、CLIP/SAM 2e-6、其他模块 2e-4。论文未公开的参数在 `PAPER_REPRODUCTION.md` 中逐项说明。

### 显存调整

论文硬件是 4×48GB A6000。普通显卡建议先修改：

```yaml
train:
  batch_size: 1
model:
  class_chunk_size: 2
```

`class_chunk_size` 只对逐类 SAM/decoder 分块，不改变结果。仍然 OOM 时，可暂时将 `num_blocks` 改为 1 做课程演示；正式结果应恢复为 4。

## 开放词汇评估

默认配置评估 ADE20K A-150：

```text
data/ADE20K/
├── images/validation/*.jpg
└── annotations/validation/*.png
```

运行：

```bash
bash scripts/run.sh eval
```

切换数据集时同步修改 `configs/eval_config.yaml`：

| 协议 | `name` | 类别文件 | 标签处理 |
|---|---|---|---|
| A-150 | `ADE20K` | `classes/ade20k_150.txt` | 1..150 → 0..149，0 ignore |
| PAS-20b | `PASCAL_VOC` | `classes/voc_20.txt` | 1..20 → 0..19，背景 ignore |
| PC-59 | `PASCAL_CONTEXT` | `classes/pascal_context_59.txt` | 预处理为 0..58 |

论文还报告 A-847、PC-459 和含背景的 PAS-20。它们需要不同的官方开放词汇标注/类别元数据，当前附件没有提供，项目不会用错误映射伪造这些结果。

## 常用命令

```bash
bash scripts/run.sh setup       # 仅安装和下载权重
bash scripts/run.sh data all    # 下载 COCO-Stuff、ADE20K、VOC
bash scripts/run.sh smoke       # 快速端到端 forward
bash scripts/run.sh smoke-full  # 论文规定的 4 Block forward
bash scripts/run.sh train       # 数据检查 + 训练
bash scripts/run.sh eval        # 数据检查 + 评估
bash scripts/run.sh test        # 单元测试
```

也可直接运行：

```bash
source .venv/bin/activate
python train.py --config configs/train_config.yaml
python eval.py --config configs/eval_config.yaml
```

## 实现与论文对应

- `models/clip_wrapper.py`：CLIP vision/language encoder、336 位置编码插值、attention-only fine-tuning；
- `models/ppg.py`：论文图 3 的 spatial softmax、α 阈值、坐标 k-means、最大概率 point；
- `models/sam_block.py`：SAM 原生 PromptEncoder、稀疏 point、稠密 mask、预训练 TwoWayAttentionBlock；
- `models/vlf_block.py`：论文图 4 的 window vision attention 和无位置编码 linear language attention；
- `models/decoder.py`：bilinear+3×3 Conv 与 CLIP 中间特征 skip；
- `PAPER_REPRODUCTION.md`：论文已公开设置、未公开设置与本项目假设。

## 数据与结果边界

论文正文没有公开 epoch、batch size、PPG α、loss、scheduler、增强、文本模板、SAM 型号等细节，也没有解释公式 (2) 的固定通道卷积如何兼容 20-847 个动态类别。