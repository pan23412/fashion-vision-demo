# 服装分割结果说明

本目录由以下命令真实运行生成：

```bash
python run_clothing.py --input examples --output results_clothing --device cpu
```

文件命名：

- `*_clothing_overlay.png`：服装类别颜色叠加图；
- `*_clothing_mask.png`：服装彩色语义掩码；
- `*_clothing_boxes.png`：连通区域掩码外接框，不是检测器框；
- `*_clothing_binary_mask.png`：选中服饰区域二值并集；
- `*_clothing_regions/`：逐连通区域独立二值掩码；
- `*_clothing_result.json`：区域类别、外接框、面积、平均类别概率与耗时；
- `clothing_comparison.png`：三张示例汇总对比；
- `streamlit_clothing*.png`：网页实际运行截图。

平均类别概率不是人工标注实测精度。区域编号来自连通区域，不等同于严格实例 ID。示例没有人工真值，不能据此报告项目 mIoU。
