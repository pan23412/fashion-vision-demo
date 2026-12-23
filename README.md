# Fashion Vision Demo · 时尚图像多物品检测、分割与叠加

《时尚智能》课程设计可运行项目。输入一张图片后，系统会：

1. 用 **Faster R-CNN** 检测课程指定的 7 类目标；
2. 把**每一个检测框**作为提示送入 **SAM ViT-B**，分别生成人物、手提包、背包等实例掩码；
3. 保留 **DeepLabV3** 的 `person` 区域作为课程语义分割基线；
4. 按检测类别着色，把多个实例掩码与检测框叠加到原图；
5. 通过网页或命令行保存叠加图、独立掩码、二值并集和 JSON 明细。

> 本版新增的是“检测框提示的通用逐物品分割”，不是上衣、裤子、裙子等时尚专用语义解析。SAM 不会自动补回检测器遗漏的目标；SAM 预测 IoU 只是模型自身的掩码质量估计，不是相对人工真值的准确率。

## 1. 功能展示

- 多目标检测：类别、置信度、边界框、实例编号；
- 多物品分割：每个检测目标一个独立 SAM 掩码；
- 多实例叠加：人物、手提包、背包等按类别着色，小物品后绘制；
- 基线对照：同步输出 DeepLabV3 `person` 区域叠加图；
- 结果导出：检测图、彩色掩码、二值并集、叠加图、人物基线、每目标独立掩码、JSON 和 ZIP；
- 两种入口：Streamlit 网页、目录批量推理；
- 质量检查：10 项单元测试，三张示例已实际完成 CPU 推理。

![多物品检测、分割与叠加结果](results/comparison.png)

## 2. 环境要求

- Windows 10/11、macOS 或 Linux；
- Python 3.10–3.13（本项目在 Python 3.13.16 验证）；
- 建议 8 GB 以上可用内存；
- 首次运行需联网下载约 **695 MB** 权重：Torchvision 检测/分割权重约 320 MB，SAM ViT-B 约 375 MB；
- 没有 NVIDIA 显卡也能运行，但 SAM 在 CPU 上明显慢于 GPU。

## 3. 快速开始

### 3.1 创建环境并安装依赖

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS / Linux：

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

如果 PyTorch 官方源与你的 Python 或系统不匹配，请先按 <https://pytorch.org/get-started/locally/> 安装对应版本，再执行 `pip install -r requirements.txt`。

### 3.2 启动可视化网页

```bash
streamlit run app.py
```

浏览器打开终端显示的地址，通常是 <http://localhost:8501>。选择示例或上传图片，点击“开始多物品检测与分割”。

页面提供五个结果页签：

- 多物品叠加；
- 检测框；
- 多物品掩码；
- DeepLabV3 人物基线；
- 逐物品明细与独立掩码。

### 3.3 命令行批量运行

```bash
python run_inference.py --input examples --output results --device cpu
```

只运行课程初版的 DeepLabV3 人物基线：

```bash
python run_inference.py --input examples --output results_person --device cpu --segmentation-mode person
```

调节检测阈值和叠加透明度：

```bash
python run_inference.py --input examples --output results --device cpu --score-threshold 0.50 --mask-opacity 0.45
```

## 4. 输出文件

以 `example_01_woman.jpg` 为例：

| 文件 | 内容 |
|---|---|
| `example_01_woman_detection.png` | 多目标检测框 |
| `example_01_woman_mask.png` | 多实例类别着色掩码 |
| `example_01_woman_binary_mask.png` | 所有实例掩码的二值并集 |
| `example_01_woman_overlay.png` | 多实例掩码与检测框叠加 |
| `example_01_woman_person_overlay.png` | DeepLabV3 人物基线叠加 |
| `example_01_woman_objects/` | 每个目标独立的二值 PNG 掩码 |
| `example_01_woman_result.json` | 检测框、逐实例掩码面积、模型预测分数、耗时与范围说明 |
| `comparison.png` | 所有输入图的原图、检测、掩码与叠加对比 |

JSON 中：

- `objects` 是逐实例结果，`instance_id` 与检测框编号一致；
- `object_union_pixel_ratio` 是多实例掩码并集占整图比例；
- `person_pixel_ratio` 是 DeepLabV3 人物基线占整图比例；
- `sam_predicted_iou` 是 SAM 自身预测并裁剪到 `[0,1]` 用于显示的质量分数，**不是实测 IoU**；
- `timing_seconds` 是当前机器、当前图片的一次运行记录。

## 5. 已运行示例

三张图均为 **768×1024 的 AI 生成测试图**，不是公开真实数据集，也没有人工边界框或像素真值。下表只证明当前流程可运行，不能用于宣称 mAP、mIoU 或泛化性能。

| 示例 | 检测与逐实例掩码 | 检测置信度 | 多物品掩码并集 | CPU 总耗时 |
|---|---|---|---:|---:|
| 女装风衣与手袋 | person + handbag，各 1 个掩码 | 0.9996 / 0.9978 | 23.8656% | 8.3643 s |
| 男装夹克与双肩包 | person + backpack，各 1 个掩码 | 0.9995 / 0.9434 | 20.8680% | 8.1504 s |
| 双人穿搭 | 2 个 person，分别 2 个掩码 | 0.9998 / 0.9995 | 24.8287% | 8.3073 s |

完整检测框、逐物品像素面积、SAM 预测分数和分模型耗时见 `results/*_result.json`。

## 6. 实现方法

### 6.1 多目标检测

使用 Torchvision `fasterrcnn_resnet50_fpn(weights="COCO_V1")`，保留课程类别：

`person、backpack、umbrella、handbag、tie、suitcase、bottle`

默认检测阈值为 `0.50`，坐标裁剪到原图范围，再执行类别内 NMS（IoU 阈值 `0.45`）去除重复框。

### 6.2 检测框引导的逐物品分割

1. 对整张图计算一次 SAM 图像嵌入；
2. 将每个 Faster R-CNN 检测框转换为 SAM box prompt；
3. 每个框生成 3 个候选掩码，选择 SAM 预测 IoU 最高者；
4. 填充封闭背景孔洞，减少人物区域内部空洞；
5. 掩码尺寸恢复原图，记录独立实例和像素面积；
6. 大面积实例先绘制，手提包、背包等小物品后绘制，降低遮挡。

实例类别名称继承 Faster R-CNN，SAM 本身不负责给出这些课程类别。

### 6.3 DeepLabV3 人物基线

保留 `deeplabv3_resnet50(weights="COCO_WITH_VOC_LABELS_V1")`，同时要求 `argmax` 为 `person` 且人物概率不低于 `0.50`，最近邻恢复到原图尺寸。通用权重不包含上衣、裤子、裙子等类别，因此该分支只作为人物区域基线。

## 7. 项目结构

```text
fashion-vision-demo/
├── app.py                     # Streamlit 多物品可视化
├── run_inference.py           # 命令行批量推理
├── requirements.txt
├── fashion_vision/
│   ├── models.py              # 三种预训练模型与 SAM 权重下载
│   ├── pipeline.py            # 检测、逐实例分割与结果序列化
│   ├── visualize.py           # 多实例着色、并集和叠加
│   ├── labels.py              # 课程类别与中英文名称
│   └── image_io.py            # 图片读写
├── examples/                  # 三张 AI 生成示例
├── results/                   # 已运行的图片、JSON 与独立掩码
├── tests/test_core.py         # 10 项核心单元测试
└── docs/
    ├── course-paper.md        # 论文源稿
    ├── presentation-script.md # 答辩讲稿
    └── system_architecture.png
```

## 8. 运行测试

```bash
python -m pytest -q
```

当前验证结果：**10 passed**。测试覆盖课程类别、坐标裁剪、退化框、类别内 NMS、可视化尺寸、透明度校验、小配件后绘制、实例并集、JSON 序列化和封闭孔洞填充。

## 9. 课程材料与提交说明

- `docs/course-paper.md`：论文可编辑源稿；
- `docs/presentation-script.md`：11 页答辩讲稿；
- `docs/system_architecture.png`：三模型系统结构图；
- 作者、学号、班级和团队分工须按实际情况填写；
- 示例图片由 AI 生成，仅用于课程功能演示，不对应真实人物；
- 本项目使用预训练模型，不包含模型训练或人工标注数据。

## 10. 主要参考

- Faster R-CNN：<https://dl.acm.org/doi/abs/10.5555/2969239.2969250>
- DeepLabV3：<https://arxiv.org/abs/1706.05587>
- Segment Anything：<https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html>
- SAM 官方代码：<https://github.com/facebookresearch/segment-anything>
- Torchvision 模型文档：<https://docs.pytorch.org/vision/stable/models.html>

完整参考文献与指标口径见论文源稿。
