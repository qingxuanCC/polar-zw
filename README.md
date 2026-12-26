# Polar-ZW 遥感图像零水印

Polar-ZW 提供网络结构、三份预训练权重和单图登记与核验程序。输入一张 256 × 256 的 RGB 裁片，程序将指纹与固定示例水印绑定，生成独立的登记记录。验证时只需该记录、同一份权重和待核验图片。登记与核验均不会修改原图。

**Polar-ZW** provides a CUDA encoder, three pretrained checkpoints and a one-to-one zero-watermark verification demo. Install a CUDA build of PyTorch, run `python -m pip install -r requirements.txt`, then run `python example.py` from the repository root. The demo generates its own inputs and makes no network requests.

## 运行示例

可直接[下载 ZIP](https://github.com/qingxuanCC/polar-zw/archive/refs/heads/main.zip) 并解压到本地。如果使用 Git，可执行以下两条命令获取仓库。

```bash
git clone https://github.com/qingxuanCC/polar-zw.git
cd polar-zw
```

后续命令在包含 `example.py` 和 `weights/` 的仓库根目录执行。建议使用 Python 3.12 和独立虚拟环境。请根据 NVIDIA 显卡和驱动，在 [PyTorch 安装页面](https://pytorch.org/get-started/locally/)选择 CUDA 版本，先安装 PyTorch，再执行以下命令。网络推理需要 NVIDIA GPU，未提供 CPU 回退。原训练使用 PyTorch 2.5.1 和 CUDA 12.1。

```bash
python -m pip install -r requirements.txt
python example.py
```

[example.py](example.py) 使用固定随机种子生成两张合成图片，将第一张登记到临时目录，分别核验原图、逆时针旋转 90° 的副本、另一张图片和纯色图。终端打印权重摘要和每张图的 JSON 结果。程序结束后自动清理临时记录。

| 输出项 | 如何解读 |
| --- | --- |
| `original` | 同图应得到 512 位一致，通道最大差为 0 |
| `rotated_90` | 检查方向补偿后能否通过同源核验 |
| `unrelated` | 检查另一张独立生成图片的核验结果 |
| `flat` | 纯色图应返回 `accepted=false` 和 `reason=flat` |

合成示例用于检查处理流程。仓库未附带论文的原始影像、完整图库和批量评测数据，无法仅凭示例复算论文中的查库误认率或同源误拒率。

## 用自己的裁片验证

准备两张 256 × 256 的 8 位 RGB 图片。建议使用 PNG，避免保存时引入额外压缩。程序读取图片后转为 RGB，尺寸不符时会报错。多光谱原始数据需先转换到与登记端一致的显示尺度。

```bash
python demo.py register original.png record.npz
python demo.py verify original.png record.npz
python demo.py verify query.png record.npz
```

第一条命令只创建新记录，不覆盖已有文件。第二条用原图核对登记结果。第三条核验待测图。请保存好 `record.npz`，其中含打包后的绑定值、中心圆域 RGB 均值和权重摘要。

| 字段 | 含义 |
| --- | --- |
| `accepted` | 当前查询与指定登记记录是否符合判据 |
| `bits` | 最佳补偿方向的匹配位数，满分 512 |
| `channel_gap` | 三个通道均值差的绝对值中的最大值 |
| `compensation` | 最佳候选补偿角，单位为度，步长 10° |
| `cosine` | 恢复标志与示例标志的余弦相似度，仅供观察 |

缩小后的灰度极差不超过 0.0001 时，程序拒绝登记。核验此类查询图时只返回拒绝结果和原因。通过判据仅表明该图与给定记录匹配，不能据此确定唯一来源或版权归属。

## 权重与自检

| 文件 | 用途 |
| --- | --- |
| [polar17.pt](weights/polar17.pt) | 主实验和示例默认使用的权重 |
| [polar43.pt](weights/polar43.pt) | 同一网络，训练随机种子 43 |
| [polar83.pt](weights/polar83.pt) | 同一网络，训练随机种子 83 |

三份权重均为 PyTorch `state_dict`。加载时程序会将随附权重与 [SHA256SUMS](weights/SHA256SUMS) 比对。登记和核验必须使用同一份权重。更换权重时请另建记录。

```bash
python example.py --weights weights/polar43.pt
python demo.py register original.png record43.npz --weights weights/polar43.pt
python demo.py verify query.png record43.npz --weights weights/polar43.pt
```

运行 [test_model.py](test_model.py) 可自行检查三份权重、网络参数量和输出尺寸、匹配阈值、同图和旋转图核验、异图和纯色图处理，以及覆盖保护和权重不匹配时的行为。

```bash
python test_model.py
```

## 方法与源码

1. [图像预处理](polarzw/images.py) 将 RGB 图按面积平均缩小至 64 × 64，再转换为灰度。独立在原图中心半径 112 像素的圆内计算并取整 RGB 三通道均值。
2. [网络结构](polarzw/model.py) 在 32 个半径和 128 个角度上进行双线性采样。六个卷积模块只在角向循环填充，输出通道依次为 16、16、24、24、32、32。最后的 1 × 1 卷积输出 2 × 4 × 32 个数，减去各行角向均值并归一化，按正负编码为 256 位。
3. [指纹提取](polarzw/fingerprint.py) 按 10° 间隔构造 36 个补偿方向。网络指纹沿角向循环移位。每个方向取灰度图二维 DCT 的左上角 16 × 16 系数，严格大于下中位数的位置记为 1，得到另 256 位。
4. [登记与核验](polarzw/watermark.py) 将原方向指纹与 512 位示例标志逐位异或。核验时在同一补偿方向上合计两个分支的一致位数，取 36 个方向中的最大值。低于 332 位拒绝，332 至 359 位仅在 `channel_gap ≤ 4` 时接受，达到 360 位直接接受。

引用本项目时，建议同时记录代码提交号和所用权重文件名，以区分不同版本和随机种子。
