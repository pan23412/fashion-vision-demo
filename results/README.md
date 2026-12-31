# 结果目录说明

本目录保存三张 AI 生成示例在当前 Windows CPU 环境中的真实运行输出。

- `*_detection.png`：Faster R-CNN 多目标检测框；
- `*_mask.png`：SAM 逐物品类别着色掩码；
- `*_binary_mask.png`：全部实例掩码的二值并集；
- `*_overlay.png`：多物品掩码与检测框叠加；
- `*_person_overlay.png`：DeepLabV3 `person` 区域基线；
- `*_objects/`：每个检测目标独立的二值掩码；
- `*_result.json`：检测框、逐实例像素面积、SAM 预测分数与分模型耗时；
- `comparison.png`：三图的原图、检测、掩码和叠加对比；
- `streamlit_app.png`、`streamlit_results.png`：网页实际运行截图。

三张输入图均为 768×1024 的 AI 生成测试图，不是公开数据集，也没有人工检测框或像素真值。因此结果用于验证系统流程和展示多物品叠加，不构成项目 mAP、mIoU 或识别准确率结论。

`sam_predicted_iou` 是 SAM 自身的掩码质量预测，经过 `[0,1]` 裁剪用于显示，不是相对人工真值计算的 IoU。检测器未发现的物品不会被 SAM 自动补回。
