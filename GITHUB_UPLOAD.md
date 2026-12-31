# GitHub 上传与公开链接说明

本项目文件已经按仓库结构整理。公开链接必须在真实上传后生成，不能预先编造。

## 方式一：只用浏览器上传（不需要安装 Git）

1. 将交付的 `fashion-vision-demo.zip` 解压，得到 `fashion-vision-demo/`。
2. 登录 GitHub，选择 **New repository**。
3. Repository name 建议填写 `fashion-vision-demo`，可见性选择 **Public**。
4. 为避免与已有文件冲突，可不勾选自动添加 README、`.gitignore` 或 License；仓库已包含这些文件。
5. 创建后进入 **uploading an existing file**，把解压目录中的文件和文件夹上传。也可以分批上传，但必须保持目录结构。
6. 提交后检查：
   - 根目录能看到 `README.md`、`requirements.txt`、`app.py`、`run_inference.py`、`LICENSE`。
   - `.gitignore` 与 `.streamlit/config.toml` 已上传。
   - `fashion_vision/`、`examples/`、`results/`、`tests/`、`docs/` 均存在。
   - README 中的 `comparison.png`、`clothing_comparison.png` 和网页截图能正常显示。
7. 仓库首页的真实地址通常为 `https://github.com/你的用户名/fashion-vision-demo`，确认能公开访问后，再把该地址填入课程论文和答辩材料。

> GitHub 网页上传有单次文件数量和单文件大小限制。本仓库不包含虚拟环境或模型权重；服装分支约 110 MB，多物品三个模型约 695 MB，全部分支约 805 MB，均在首次运行时下载。

## 方式二：使用 Git 命令行

在解压后的项目根目录执行，并将 `<YOUR_ACCOUNT>` 替换为真实 GitHub 用户名：

```sh
git init
git add .
git commit -m "Initial commit: multi-object FashionLens course demo"
git branch -M main
git remote add origin https://github.com/<YOUR_ACCOUNT>/fashion-vision-demo.git
git push -u origin main
```

如果远程仓库已自动创建 README 等文件，先核对并整合远程内容，避免直接覆盖他人或已有提交。

## 上传前检查

```sh
python -m pip install -r requirements-dev.txt
pytest
python run_inference.py --input examples --output results --device cpu
```

- [ ] `pytest` 显示 17 项通过。
- [ ] 三张示例及真实输出均保留。
- [ ] README 运行步骤可执行，结果图片可显示。
- [ ] 未上传 `.venv/`、`__pycache__/`、`.pytest_cache/`、模型权重或私人文件。
- [ ] 示例仍明确标注为 AI 生成测试图。
- [ ] 文中区分 SAM 逐物品通用掩码与 SegFormer 服装专用语义掩码，没有混用两者类别口径。
- [ ] 服装连通区域和掩码外接框没有被写成严格实例或检测器框。
- [ ] 没有把 SAM 预测 IoU 或服装平均类别概率写成人工真值上的实测精度。
- [ ] 仓库为 Public，并在无登录状态下验证链接可访问。
- [ ] 作者、学号、班级、团队分工和真实仓库 URL 已按实际补齐。
