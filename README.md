# Fashion Vision Demo · 时尚服装与多物品检测分割系统

《时尚智能》课程设计可运行项目，当前包含三个互补分支：

1. **服装专用分割（新增）**：SegFormer B2 Clothes 直接输出上衣、裤子、裙子、连衣裙、鞋帽、包等服装语义掩码，再提取连通区域、掩码外接框并完成颜色叠加；
2. **多物品检测与逐目标分割**：Faster R-CNN 检测课程 7 类目标，每个检测框分别引导 SAM ViT-B 生成通用实例掩码；
3. **课程人物基线**：保留 DeepLabV3 `person` 区域，不把人物掩码冒充为精细服装解析。

网页、命令行、独立掩码、JSON 和完整结果 ZIP 均已提供。当前版本为 **3.0.0**。

## 1. 服装专用分支

支持从 18 类人体与服饰标签中选择以下服饰类别：

| 类别 | 中文 | 类别 | 中文 |
|---|---|---|---|
| Upper-clothes | 上衣 | Dress | 连衣裙 |
| Skirt | 裙子 | Pants | 裤子 |
| Hat | 帽子 | Sunglasses | 太阳镜 |
| Belt | 腰带 | Scarf | 围巾 |
| Left-shoe / Right-shoe | 左鞋 / 右鞋 | Bag | 包 |

处理流程：

```text
输入图片 → SegFormer B2 Clothes 语义解析
        → 选择服装/配饰类别 → 每类按 8 连通区域拆分
        → 面积过滤与掩码外接框 → 独立掩码、类别着色和叠加导出
```

**边界说明：**这是真实服装专用语义分割。外接框由掩码计算，不是检测器框；连通区域也不保证等于严格实例，接触的同类衣服可能合并，断开部分可能拆分。平均类别概率不是人工真值上的实测精度。

![服装检测框式展示、分割与叠加](results_clothing/clothing_comparison.png)

## 2. 多物品与人物基线分支

- Faster R-CNN 检测 `person、backpack、umbrella、handbag、tie、suitcase、bottle`；
- 每个检测框作为 SAM box prompt，逐目标生成 3 个候选并选择最高预测分；
- 填充封闭背景孔洞，按检测类别着色，大区域先画、小物品后画；
- 保留 DeepLabV3 `person` 基线；
- 导出检测图、彩色掩码、二值并集、叠加图、人物基线、逐目标掩码和 JSON。

![多物品检测、分割与叠加](results/comparison.png)

SAM 的类别名称继承 Faster R-CNN，不会补回漏检目标；SAM 预测 IoU 也不是相对人工真值的实测 IoU。

## 3. 环境与安装

- Windows 10/11、macOS 或 Linux；
- Python 3.10–3.13，本项目在 Python 3.13.16 验证；
- 建议 8 GB 以上可用内存；
- 仅运行服装分支首次下载约 **110 MB** 权重；多物品三个模型约 **695 MB**；全部分支约 **805 MB**；
- 没有 NVIDIA 显卡也能运行。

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

如果 PyTorch 官方源与系统不匹配，请先按 <https://pytorch.org/get-started/locally/> 安装对应版本。

服装模型官方来源为 `mattmdjaga/segformer_b2_clothes`。为适应当前网络，下载端点默认使用 `https://hf-mirror.com`；需要官方端点时可设置：

```bash
export FASHIONLENS_HF_ENDPOINT=https://huggingface.co
```

Windows PowerShell 使用 `$env:FASHIONLENS_HF_ENDPOINT="https://huggingface.co"`。

## 4. 启动可视化网页

```bash
streamlit run app.py
```

浏览器通常是 <http://localhost:8501>：

- 首页 `app`：多物品检测、SAM 逐目标分割与 DeepLabV3 人物基线；
- `Clothes` 页面：服装专用分割与叠加，也可从首页入口进入。

服装页面支持类别选择、最小连通区域占比、透明度、示例或上传图片，并提供：

1. 服装叠加；
2. 彩色掩码；
3. 掩码外接框；
4. 逐区域明细与独立二值掩码；
5. PNG、JSON、完整 ZIP 下载。

## 5. 命令行运行

服装专用分割：

```bash
python run_clothing.py --input examples --output results_clothing --device cpu
```

只保留上衣、裙子、裤子和连衣裙：

```bash
python run_clothing.py --input examples --output results_garments --garments-only
```

多物品检测与 SAM 分割：

```bash
python run_inference.py --input examples --output results --device cpu
```

DeepLabV3 人物基线：

```bash
python run_inference.py --input examples --output results_person --device cpu --segmentation-mode person
```

## 6. 服装输出文件

以 `example_01_woman.jpg` 为例：

| 文件 | 内容 |
|---|---|
| `example_01_woman_clothing_overlay.png` | 服装类别掩码叠加图 |
| `example_01_woman_clothing_mask.png` | 服装彩色语义掩码 |
| `example_01_woman_clothing_boxes.png` | 连通区域外接框，不是检测框 |
| `example_01_woman_clothing_binary_mask.png` | 所有选中服饰区域二值并集 |
| `example_01_woman_clothing_regions/` | 每个连通区域独立二值掩码 |
| `example_01_woman_clothing_result.json` | 类别、外接框、面积、平均类别概率、耗时与范围说明 |
| `clothing_comparison.png` | 三张示例的原图、外接框、掩码和叠加对比 |

JSON 中 `mean_class_probability` 是区域内模型 softmax 概率均值，不是检测置信度或项目实测精度。

## 7. 实际运行结果

三张图均为 **768×1024 的 AI 生成测试图**，没有人工边界框或像素真值。以下只记录当前流程的真实运行输出，不用于宣称项目 mAP 或 mIoU。

### 7.1 服装专用分支，CPU 单次批量运行

| 示例 | 类别数 | 连通区域数 | 服饰覆盖率 | 总耗时 |
|---|---:|---:|---:|---:|
| 女装风衣与手袋 | 5 | 6 | 20.0363% | 1.1178 s |
| 男装夹克与双肩包 | 4 | 4 | 18.7328% | 0.7639 s |
| 双人穿搭 | 6 | 12 | 19.2458% | 0.9766 s |

女装网页另一次实际点击结果：5 类、6 区域、20.04%、总耗时 0.99 s、CPU。完整明细见 `results_clothing/*_result.json`。

### 7.2 多物品分支，CPU 单次批量运行

| 示例 | 检测与逐实例掩码 | 多物品掩码并集 | 总耗时 |
|---|---|---:|---:|
| 女装风衣与手袋 | person + handbag，各 1 个 | 23.8656% | 8.3643 s |
| 男装夹克与双肩包 | person + backpack，各 1 个 | 20.8680% | 8.1504 s |
| 双人穿搭 | 2 个 person，各 1 个 | 24.8287% | 8.3073 s |

## 8. 项目结构

```text
fashion-vision-demo/
├── app.py                      # 多物品网页与服装页面入口
├── pages/1_Clothes.py          # 服装专用可视化页面
├── run_clothing.py             # 服装批量推理与导出
├── run_inference.py            # 多物品批量推理与导出
├── fashion_vision/
│   ├── clothing.py             # SegFormer、连通区域、掩码外接框与叠加
│   ├── models.py               # Faster R-CNN、DeepLabV3、SAM
│   ├── pipeline.py             # 多目标逐实例流程
│   └── visualize.py            # 通用可视化
├── examples/                   # 三张 AI 生成测试图
├── results_clothing/           # 服装结果、独立区域掩码与网页截图
├── results/                    # 多物品结果与独立实例掩码
├── tests/
│   ├── test_core.py            # 10 项多物品测试
│   └── test_clothing.py        # 7 项服装测试
└── docs/
    ├── clothing-extension.md   # 服装分支技术与结果说明
    ├── course-paper.md         # 多物品版论文源稿
    └── presentation-script.md  # 多物品版11页答辩讲稿
```

## 9. 测试

```bash
python -m pytest -q
```

当前验证结果：**17 passed**。服装测试覆盖类别映射、掩码外接框、连通区域拆分、噪声过滤、类别着色、JSON 序列化和无真实权重的端到端假模型流程；三张示例则使用真实模型另行运行验证。

## 10. 课程材料与参考

- 服装扩展说明：`docs/clothing-extension.md`；
- 多物品论文源稿：`docs/course-paper.md`；
- 多物品版答辩讲稿：`docs/presentation-script.md`；
- 作者、学号、班级和团队分工仍须按实际情况填写；
- 示例由 AI 生成，仅用于课程功能演示。

主要参考：

- SegFormer B2 Clothes 模型卡片：<https://huggingface.co/mattmdjaga/segformer_b2_clothes>
- Faster R-CNN：<https://dl.acm.org/doi/abs/10.5555/2969239.2969250>
- DeepLabV3：<https://arxiv.org/abs/1706.05587>
- Segment Anything：<https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html>
