# 基于预训练模型的时尚图像服装检测与解析演示系统

作者：________　学号：________　班级：________

> 版本说明：本稿对应多物品版课程论文。后续新增的服装专用 SegFormer 分支及真实结果另见 `docs/clothing-extension.md`，尚未合并进本论文正文。

**摘要：**针对时尚图像中多个人物及随身物品需要分别定位、分割和叠加显示的问题，设计并实现了一个基于预训练模型的多物品检测与解析演示系统。系统以Faster R-CNN ResNet-50 FPN完成课程指定7类目标检测，将每个检测框作为提示输入Segment Anything Model（SAM）ViT-B，逐目标生成实例掩码，同时保留DeepLabV3 ResNet-50的person区域作为语义分割基线。后处理包括类别内重复框去重、SAM候选掩码选择、封闭孔洞填充、原图尺寸恢复、类别着色和逐实例叠加，并提供独立二值掩码、叠加图、JSON与ZIP导出。系统具有命令行和Streamlit网页两种入口。使用3张AI生成穿搭图在CPU环境下验证，每张图均保留2个检测目标并生成2个实例掩码，多物品掩码并集占比为20.87%～24.83%，单次总耗时为8.15～8.36 s；10项单元测试全部通过。结果说明该系统能够把人物、手提包、背包及多个人物分别转换为可保存、可检查的掩码结果。当前输出仍属于检测框引导的通用物品分割，不是上衣、裤子等时尚专用语义解析；SAM预测分数也不等同于人工真值上的实测精度。

**关键词：**时尚智能；目标检测；实例分割；Faster R-CNN；Segment Anything Model；DeepLabV3；可视化

## 1 引言

时尚智能是计算机视觉与服装场景交叉形成的研究方向，其任务不仅包括识别图像中“有什么”，还包括确定服装及相关目标“在哪里”、不同像素“属于什么区域”，并进一步服务于服装检索、属性分析、搭配理解和虚拟试衣等应用。DeepFashion数据集包含80万级以上服装图像，并提供类别、属性、服装关键点和跨场景对应关系等标注，说明丰富的视觉标注对于服装识别与检索研究具有重要价值[1]。与完整的时尚分析系统相比，课程演示更需要把核心模型、处理流程和视觉结果以清晰、可复现的方式连接起来。

课件将服装检测划分为基于边界框和基于关键点的检测，将服装解析解释为对人物所穿服装及配饰进行像素级定位与类别描述。边界框适合快速标出人物、包和其他目标的位置，像素级掩码则能够更直观地显示目标覆盖区域。初版系统把Faster R-CNN检测框与DeepLabV3人物语义掩码结合，但手提包和背包只有检测框，没有独立分割区域，双人物也共用同一语义掩码。为解决这一展示缺口，本版在保留课程双模型基线的基础上增加SAM，使每个检测目标分别获得实例掩码，再按检测类别着色叠加。

本工作的目标不是提出新的网络结构，也不是在有限示例上追求精度结论，而是完成一个可实际运行的课程工程。主要工作包括：第一，整合Faster R-CNN、DeepLabV3和SAM，保留课件指定的7个检测类别及人物基线；第二，实现检测框提示的逐物品分割、候选掩码选择、孔洞填充、小物品优先保留和多实例叠加；第三，提供网页与批量推理入口，保存逐物品掩码、可视化图片和JSON记录，并用3张不同穿搭图片及10项单元测试验证系统功能。

## 2 相关技术介绍

### 2.1 服装检测、语义分割与实例掩码

服装检测的任务重点是定位，通常用矩形坐标描述目标范围，并同时给出类别与置信度。语义分割为每个像素预测类别，但同一类别的多个目标可能被合并为一个区域；实例掩码则进一步区分“哪一个目标”。本系统同时保留三种结果：Faster R-CNN给出多目标边界框，DeepLabV3给出person语义区域，SAM根据单个检测框生成对应该目标的通用实例掩码。这样既能对照课程初版的人物区域，也能独立查看人物、手提包、背包等每个检测目标。

### 2.2 Faster R-CNN、ResNet与FPN

Faster R-CNN是两阶段目标检测方法。其核心组成区域建议网络（Region Proposal Network，RPN）与检测网络共享整图卷积特征，在特征图上预测候选位置的目标可能性和边界回归信息，再由后续检测头完成类别判断与位置修正[2]。对课程演示而言，模型输出中的boxes、labels和scores分别对应边界框、类别编号与置信度，便于进行任务相关筛选和可视化。

ResNet通过残差连接学习相对于输入的残差映射，使较深的网络更易于优化[3]。本系统使用ResNet-50作为主干网络。由于时尚图片中的人物、手提包和背包可能具有明显不同的尺度，仅依赖单层特征不利于兼顾语义与定位。特征金字塔网络（Feature Pyramid Network，FPN）通过自顶向下路径和横向连接，在多个尺度上构建具有高层语义的特征图[4]，因此适合作为本系统的通用检测基础。

### 2.3 DeepLabV3语义分割

DeepLabV3使用空洞卷积扩大特征感受野并控制特征响应分辨率，通过级联或并行的多空洞率结构捕获多尺度上下文，其改进的空洞空间金字塔池化还融合图像级全局信息[5]。本系统使用DeepLabV3 ResNet-50预训练模型，对输出logits在类别维执行softmax，同时计算每个像素的最大响应类别。只有预测类别为person且person概率达到设定阈值的像素才进入人物基线掩码。该结果用于保留课程语义分割流程，并与新增逐物品结果进行对照。

### 2.4 Segment Anything Model

Segment Anything Model（SAM）是一种可提示分割模型，由图像编码器、提示编码器和掩码解码器组成，支持点、框和掩码等提示形式[11]。图像编码器提取整图嵌入，提示编码器表示空间条件，掩码解码器结合两者预测目标区域。SAM针对歧义提示可以输出多个候选掩码，并为候选结果预测估计IoU[11]。本项目使用ViT-B版本，把Faster R-CNN的每个检测框作为box prompt；整图嵌入只计算一次，再逐框生成3个候选掩码并选择模型预测分数最高者。该分数只是SAM自身的质量估计，不是相对人工标注计算的IoU。

### 2.5 预训练数据、类别范围与迁移边界

PASCAL VOC提供通用视觉类别及标准评价方法[6]，COCO则面向复杂日常场景中的目标识别与实例定位[7]。Torchvision检测权重COCO_V1在COCO-val2017上的官方box mAP为37.0；分割权重COCO_WITH_VOC_LABELS_V1使用COCO子集中的VOC 20类进行训练，官方页面报告mIoU 66.4和pixel accuracy 92.4[9-10]。这些数字属于模型在官方通用验证集上的结果，不是本项目3张示例图上的实测精度。

根据课件示例，本系统保留person、backpack、umbrella、handbag、tie、suitcase和bottle共7类。DeepLabV3分割权重不包含上衣、裤子、裙子等独立服装标签；SAM虽然能生成通用物品掩码，但本项目中的类别名称仍继承检测器，检测器遗漏的物品不会被SAM自动补回。因此，多物品输出不能被解释为完整的时尚服装解析，更不能据3张无人工真值示例宣称识别准确率或分割mIoU。

## 3 系统实现

### 3.1 总体结构与运行环境

系统采用“输入层—模型层—后处理层—展示与保存层”的结构。输入层读取本地示例或用户上传图片并统一转换为RGB；模型层执行Faster R-CNN检测、DeepLabV3人物基线分割和SAM逐实例分割；后处理层完成类别筛选、类别内非极大值抑制、候选掩码选择、孔洞填充、尺寸恢复和类别着色；展示与保存层生成检测图、多实例彩色掩码、二值并集、叠加图、人物基线图及每个物品的独立掩码，并记录JSON元数据。系统流程如图1所示。

[[FIGURE:system_architecture.png|图1 多物品检测、分割与叠加系统流程|6.3]]

本项目基于PyTorch实现。PyTorch采用命令式编程方式，模型定义、数据处理和调试均可用常规Python程序表达[8]。本次验证环境为Python 3.13.16、torch 2.16.0+cpu、torchvision 0.29.2+cpu，并使用Streamlit、Pillow、NumPy和segment-anything完成交互与图像处理。首次加载模型时需联网下载约695 MB权重，其中原Torchvision权重约320 MB，SAM ViT-B约375 MB，之后可读取本地缓存。设备参数支持auto、cpu和cuda，整个课程演示不需要重新训练模型。

### 3.2 检测分支实现

检测分支直接加载FasterRCNN_ResNet50_FPN_Weights.COCO_V1及对应预处理。输入张量被缩放到0～1范围后送入评估模式的模型，在torch.inference_mode()环境中获得预测结果。随后遍历boxes、scores和labels：先排除低于置信度阈值的结果，再检查类别是否属于课程指定的7类，最后把边界框坐标限制在原图宽度和高度范围内，并删除宽或高小于2像素的退化区域。

预训练模型自身包含非极大值抑制，但在男装示例的早期输出中仍出现两个高度重叠的backpack框。为改善演示可读性，系统增加固定IoU阈值0.45的类别内非极大值抑制。该过程按置信度从高到低遍历候选框，若当前框与已保留框类别相同且交并比大于阈值，则舍弃当前框；不同类别即使空间重叠也不会相互抑制。最终男装示例保留1个backpack框和1个person框。该修正只针对同类重复检测，不应被解释为提高了模型在数据集上的准确率。

### 3.3 DeepLabV3人物基线与坐标恢复

分割基线加载DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1及官方预处理。输入图像被双线性缩放到短边520，随后缩放到0～1并使用给定均值和标准差归一化[10]。课件示例中的Resize与CenterCrop便于展示基本API，但中心裁剪可能改变人物和随身物品的空间组成，也会增加检测框与掩码对齐的复杂度。因此，本项目采用权重自带预处理，并在模型输出后将掩码恢复到原图尺寸。

系统先取得person类别索引，再根据softmax概率与argmax类别生成低分辨率二值掩码，使用最近邻插值恢复到原始宽度和高度，以避免插值产生新的类别值。人物像素占比定义为该掩码像素数与整图像素数之比，它描述区域大小，不是分割准确率。新增SAM后，该分支仍同步运行并单独保存人物基线叠加图，便于比较通用语义区域与逐实例结果的差异。

### 3.4 SAM逐物品分割与多实例叠加

SAM分支加载Meta官方ViT-B权重。系统先对RGB原图执行一次图像编码，再把每个保留检测框的左上角和右下角坐标转换为box prompt。每个目标生成3个候选掩码，按SAM预测IoU选择最高分候选，并将用于显示的分数裁剪到[0,1]；随后使用二值孔洞填充修补完全封闭的背景区域，减少人物掩码内部空洞。处理后的每个实例记录instance_id、检测类别、检测置信度、边界框、掩码像素数、像素占比、SAM预测分数和掩码来源。

可视化时，掩码面积大的实例先绘制，手提包、背包等较小物品后绘制，避免人物区域完全遮住随身物品。颜色由检测类别决定，同一类别的多个实例使用相同颜色，但通过实例编号和独立PNG文件区分。系统同时计算所有实例掩码的逻辑并集，用于生成二值掩码和object_union_pixel_ratio；逐实例叠加采用0.45不透明度，最后绘制检测框、类别与置信度。该并集比例只表示多物品覆盖面积，不能作为分割精度。

### 3.5 可视化界面与数据保存

系统提供两种使用方式。命令行入口run_inference.py支持单张图片或图片目录，默认执行SAM多物品模式，也可通过segmentation-mode参数切换为人物基线。每张图片生成_detection.png、_mask.png、_binary_mask.png、_overlay.png、_person_overlay.png、_result.json和独立实例掩码目录，目录处理结束后生成总对比图。JSON记录图像尺寸、三种模型名称、分割模式、阈值、逐检测目标、逐实例掩码、两类像素占比以及检测、DeepLabV3、SAM和总耗时。

网页入口app.py使用Streamlit构建中文界面。用户可以选择示例或上传JPG、PNG、WebP图片，调整计算设备、分割模式、检测置信度阈值、人物概率阈值和叠加不透明度。结果区以5个页签展示多物品叠加、检测框、多物品掩码、人物基线和逐物品明细，并支持查看每个实例的独立掩码，下载叠加PNG、推理JSON及完整结果ZIP。网页与命令行调用同一个run_inference核心函数，避免两套处理逻辑产生不一致。

### 3.6 测试素材与可复现性设计

测试素材包括女装风衣与手袋、男装夹克与双肩包、双人穿搭3张图片，均为AI生成测试图，统一为768×1024像素。选择这3种构图是为了覆盖人物与随身物品、重复同类框处理以及双人物独立实例等演示情形，而不是构造具有统计代表性的数据集。仓库保留原图、结果图和JSON，并明确素材属性，防止把生成图误写成真实街拍或公开实验数据集。

核心逻辑设置10项单元测试，分别检查课程7类、越界坐标裁剪、退化框剔除、可视化尺寸、非法透明度、类别内NMS、小配件后绘制、实例掩码并集、实例JSON序列化和封闭孔洞填充。当前测试结果为10 passed。结合真实批量推理和网页端实际点击验证，可以从函数、命令行和交互界面三个层面检查系统的可运行性。

## 4 演示结果与分析

### 4.1 演示设置

本次演示使用默认参数：检测置信度阈值0.50、DeepLabV3人物概率阈值0.50、叠加不透明度0.45、类别内NMS阈值0.45，分割模式为SAM多物品。三张图片均在同一CPU环境下依次处理，模型未进行额外训练或微调。运行记录反映当前机器、当前图片与当前参数下的单次表现，不作为跨设备速度比较或模型精度评价。

### 4.2 多物品检测、分割与叠加结果

表1 三张示例的最终真实运行记录

| 示例 | 检测目标与实例掩码 | 检测置信度 | 多物品掩码并集 | 总耗时/s | 设备 |
|---|---|---|---:|---:|---|
| 女装 | person、handbag，各1个掩码 | 0.9996、0.9978 | 23.8656% | 8.3643 | CPU |
| 男装 | person、backpack，各1个掩码 | 0.9995、0.9434 | 20.8680% | 8.1504 | CPU |
| 双人 | 2个person，分别2个掩码 | 0.9998、0.9995 | 24.8287% | 8.3073 | CPU |

图2按照原图、检测结果、多物品掩码和叠加结果四列展示三张示例。女装图中person和handbag分别生成掩码，人物与手提包像素占比分别为22.1110%和1.7548%，多物品并集占比23.8656%，总耗时8.3643 s。男装图中person和backpack分别生成掩码，像素占比分别为20.7568%和1.8583%，并集占比20.8680%，总耗时8.1504 s。双人图中两个person分别获得独立实例掩码，像素占比分别为13.4594%和11.3693%，并集占比24.8287%，总耗时8.3073 s。

[[FIGURE:../results/comparison.png|图2 三张AI生成测试图的多物品检测、掩码与叠加结果|6.3]]

从叠加结果看，手提包和背包不再只是检测框，而是能够与人物区域分别着色的独立掩码；双人物也分别保存了实例文件。大区域先绘制、小物品后绘制使随身物品在叠加图中保持可见，三候选选择与孔洞填充改善了初轮人物掩码中的封闭空洞。需要指出的是，双人图中的同类实例仍采用相同类别颜色，实例差异主要由编号和独立掩码文件体现；掩码是否准确仍需人工真值评价，不能仅凭视觉效果给出mIoU。

网页实测同样完成了从示例选择到多物品结果展示的流程。点击“开始多目标检测与逐物品分割”后，页面出现2个检测目标、2个实例掩码、23.9%多物品掩码占比、约9.14 s和CPU等信息，5个结果页签以及PNG、JSON、ZIP下载按钮均正常显示。图3为网页端真实运行截图，表明系统能够由用户触发推理并生成新输出。

[[FIGURE:../results/streamlit_results.png|图3 Streamlit网页端多物品实际推理结果|2.7]]

### 4.3 系统优点

第一，系统在保留Faster R-CNN与DeepLabV3课程基线的同时，新增逐物品SAM掩码，改进了初版只能显示人物区域的问题。第二，检测、彩色掩码、二值并集、逐实例文件和叠加结果同时保留，既能观察最终图片，也能独立检查每个目标。第三，网页和命令行共享核心流程，示例、输出和JSON均可随仓库保存，降低了复现和答辩演示成本。第四，系统明确区分检测置信度、SAM预测分数和真实评价指标，并对重复框、孔洞、小物品遮挡及非法输入进行工程处理。

### 4.4 不足与适用范围

当前最主要的不足是输出仍不是时尚专用语义解析。SAM掩码由检测框提示，类别名称来自Faster R-CNN；检测器漏检时，后续不会自动生成对应物品。person掩码包含人体皮肤、头发及服装，手提包和背包的边界也可能受遮挡、复杂背景、目标尺度和提示框偏差影响。课程筛选的7类只覆盖部分人物与随身物品，大量服装属性与类别不在输出范围内。

此外，SAM ViT-B增加了权重下载量和CPU推理耗时，当前三次总耗时约8.15～8.36 s，其中SAM分支约6.10～6.24 s，不能沿用初版双模型约2 s的速度口径。本次素材为AI生成图片且没有人工边界框或像素级真值，因而不能据此计算本项目的mAP或mIoU；SAM预测IoU只是模型自身质量估计，也不能替代实测精度。后续应建立具有人工标注的真实测试集，并分别报告检测与分割指标。

## 5 总结

本课题完成了基于预训练模型的时尚图像多物品检测与解析演示系统。系统以Faster R-CNN完成课程相关目标检测，以DeepLabV3保留人物语义基线，再把每个检测框作为提示输入SAM，逐目标生成人物、手提包、背包等实例掩码，并完成类别着色、透明度融合和结果叠加。命令行与Streamlit网页两种入口均已实际运行，3张示例均实现2个检测目标对应2个实例掩码，原图、逐物品掩码、可视化结果和JSON记录得到保存，10项单元测试全部通过。

实践表明，多模型整合不仅涉及接口调用，还涉及类别体系、提示来源、坐标空间、实例标识、后处理和指标解释的一致性。后续可在保持现有工程结构的基础上，引入具有服装类别像素标注的数据集微调分割模型，扩展上衣、裤子等时尚专用解析；利用DeepFashion的类别、属性和关键点标注增加识别或检索模块；同时完善人工标注评价集和模型轻量化方案，提高定量评价能力与运行效率。

## 源代码与公开材料

项目仓库包含README、Python源码、依赖清单、示例图片、真实结果图片、逐实例掩码、测试和上传说明。GitHub公开仓库地址：**________（实际上传并验证公开可访问后填写，不使用占位链接提交）**。

## 成员分工（提交前按实际情况填写）

表2 成员分工记录

| 成员 | 姓名 | 实际分工 |
|---|---|---|
| 成员1 | ________ | ________ |
| 成员2（如有） | ________ | ________ |
| 成员3（如有） | ________ | ________ |

## 参考文献

[1] LIU Z, LUO P, QIU S, et al. DeepFashion: Powering robust clothes recognition and retrieval with rich annotations[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2016: 1096-1104. https://openaccess.thecvf.com/content_cvpr_2016/html/Liu_DeepFashion_Powering_Robust_CVPR_2016_paper.html.

[2] REN S, HE K, GIRSHICK R, et al. Faster R-CNN: Towards real-time object detection with region proposal networks[C]//Advances in Neural Information Processing Systems 28. 2015: 91-99. https://dl.acm.org/doi/abs/10.5555/2969239.2969250.

[3] HE K, ZHANG X, REN S, et al. Deep residual learning for image recognition[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2016: 770-778. DOI: 10.1109/CVPR.2016.90.

[4] LIN T Y, DOLLÁR P, GIRSHICK R, et al. Feature pyramid networks for object detection[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2017: 2117-2125. https://openaccess.thecvf.com/content_cvpr_2017/html/Lin_Feature_Pyramid_Networks_CVPR_2017_paper.html.

[5] CHEN L C, PAPANDREOU G, SCHROFF F, et al. Rethinking atrous convolution for semantic image segmentation[EB/OL]. (2017-12-05)[2026-12-23]. https://arxiv.org/abs/1706.05587.

[6] EVERINGHAM M, VAN GOOL L, WILLIAMS C K I, et al. The Pascal Visual Object Classes (VOC) challenge[J]. International Journal of Computer Vision, 2010, 88(2): 303-338. DOI: 10.1007/s11263-009-0275-4.

[7] LIN T Y, MAIRE M, BELONGIE S, et al. Microsoft COCO: Common objects in context[C]//European Conference on Computer Vision. 2014: 740-755. https://www.ri.cmu.edu/publications/microsoft-coco-common-objects-in-context/.

[8] PASZKE A, GROSS S, MASSA F, et al. PyTorch: An imperative style, high-performance deep learning library[C]//Advances in Neural Information Processing Systems 32. 2019. https://arxiv.org/abs/1912.01703.

[9] PYTORCH. fasterrcnn_resnet50_fpn: Models and pre-trained weights[EB/OL]. [2026-12-23]. https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html.

[10] PYTORCH. deeplabv3_resnet50: Models and pre-trained weights[EB/OL]. [2026-12-23]. https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.deeplabv3_resnet50.html.

[11] KIRILLOV A, MINTUN E, RAVI N, et al. Segment Anything[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision. 2023: 4015-4026. https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html.
