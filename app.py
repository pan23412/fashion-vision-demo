"""Streamlit UI for detection-guided multi-object segmentation."""

import io
import json
from pathlib import Path
import zipfile

import streamlit as st
from PIL import Image, ImageOps

from fashion_vision import load_models, run_inference
from fashion_vision.visualize import mask_to_image

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples"

st.set_page_config(page_title="FashionLens · 多物品检测分割", layout="wide")
st.markdown(
    """
    <style>
      .stApp { background: #f6f8fb; }
      [data-testid="stHeader"] { background: rgba(246,248,251,.86); }
      .hero { padding: 1.5rem 1.7rem; border: 1px solid #dce4ee;
              border-radius: 18px; background: #ffffff; margin-bottom: 1rem; }
      .hero-title { color: #0f172a; font-size: 2rem; font-weight: 750; }
      .hero-subtitle { color: #526176; margin-top: .45rem; line-height: 1.7; }
      .scope { color: #475569; font-size: .93rem; line-height: 1.65;
               padding: .8rem 1rem; background: #eef6ff; border-radius: 10px; }
      #MainMenu {visibility: hidden;}
      footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="hero-title">FashionLens · 多物品检测分割</div>
      <div class="hero-subtitle">Faster R-CNN 多目标检测 + SAM 逐物品实例掩码 + DeepLabV3 人物基线<br>
      每个检测目标分别分割、按类别着色，再与检测框叠加；支持单目标掩码和完整结果下载。</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.page_link(
    "pages/1_Clothes.py",
    label="👕 打开服装专用分割：上衣、裤子、裙子、鞋帽与包",
)

with st.sidebar:
    st.header("推理设置")
    device = st.selectbox("计算设备", ("auto", "cpu", "cuda"), index=0)
    mode_label = st.radio(
        "分割模式",
        ("SAM 多物品（推荐）", "DeepLabV3 人物基线"),
        help="多物品模式为每个 Faster R-CNN 检测框生成一个 SAM 掩码。",
    )
    segmentation_mode = "sam" if mode_label.startswith("SAM") else "person"
    score_threshold = st.slider("检测置信度阈值", 0.05, 0.95, 0.50, 0.05)
    mask_threshold = st.slider("DeepLabV3 人物概率阈值", 0.10, 0.90, 0.50, 0.05)
    mask_opacity = st.slider("掩码叠加不透明度", 0.10, 0.90, 0.45, 0.05)
    st.caption("首次运行会下载模型权重；SAM 多物品模式总计约 695 MB，CPU 推理时间会更长。")
    st.markdown(
        "<div class='scope'><b>输出范围</b><br>检测类别仍为人物、背包、雨伞、手提包、领带、行李箱和瓶子。"
        "SAM 根据检测框生成通用物品掩码，类别名称继承检测器；检测器遗漏的物品不会被单独分割。"
        "SAM 预测 IoU 不是人工标注实测精度。</div>",
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_models(device_name: str, enable_sam: bool):
    return load_models(device_name, enable_sam=enable_sam)


def result_zip(result, result_name: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        images = {
            "overlay.png": result.overlay,
            "detection.png": result.detection_image,
            "object_masks.png": result.mask_image,
            "object_union.png": result.binary_mask_image,
            "person_baseline.png": result.person_mask_image,
            "person_overlay.png": result.person_overlay,
        }
        for filename, image in images.items():
            image_buffer = io.BytesIO()
            image.save(image_buffer, format="PNG")
            archive.writestr(filename, image_buffer.getvalue())
        for instance in result.instances:
            image_buffer = io.BytesIO()
            mask_to_image(instance.mask).save(image_buffer, format="PNG")
            archive.writestr(
                f"objects/object_{instance.instance_id:02d}_{instance.label}_mask.png",
                image_buffer.getvalue(),
            )
        archive.writestr(
            "result.json",
            json.dumps(result.metadata(), ensure_ascii=False, indent=2),
        )
    return buffer.getvalue()


source_mode = st.radio("图片来源", ("选择示例", "上传图片"), horizontal=True)
image = None
image_name = "fashion"

if source_mode == "选择示例":
    example_paths = sorted(
        path for path in EXAMPLES.glob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not example_paths:
        st.warning("examples/ 中还没有示例图片，请切换到“上传图片”。")
    else:
        selected = st.selectbox("示例图片", example_paths, format_func=lambda path: path.name)
        with Image.open(selected) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image_name = selected.stem
else:
    uploaded = st.file_uploader("上传 JPG、PNG 或 WebP 图片", type=("jpg", "jpeg", "png", "webp"))
    if uploaded is not None:
        with Image.open(uploaded) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image_name = Path(uploaded.name).stem

if image is not None:
    st.subheader("输入预览")
    st.image(image, caption=f"{image_name} · {image.width}×{image.height}", width=520)

run_clicked = st.button(
    "开始多目标检测与逐物品分割",
    type="primary",
    disabled=image is None,
    use_container_width=True,
)

if run_clicked and image is not None:
    try:
        with st.spinner("正在检测并逐目标生成掩码；首次运行需要下载权重，请耐心等待……"):
            models = get_models(device, segmentation_mode == "sam")
            result = run_inference(
                image=image,
                models=models,
                score_threshold=score_threshold,
                mask_threshold=mask_threshold,
                mask_opacity=mask_opacity,
                segmentation_mode=segmentation_mode,
            )
        st.session_state["fashion_result_v2"] = result
        st.session_state["fashion_image_name_v2"] = image_name
    except Exception as exc:
        st.error(f"运行失败：{exc}")
        st.info("请检查网络、依赖和权重缓存。也可先执行 python run_inference.py --help 排查。")

result = st.session_state.get("fashion_result_v2")
if result is not None:
    result_name = st.session_state.get("fashion_image_name_v2", "fashion")
    st.divider()
    st.subheader("分析结果")
    metric_cols = st.columns(5)
    metric_cols[0].metric("检测目标", len(result.detections))
    metric_cols[1].metric("实例掩码", len(result.instances))
    metric_cols[2].metric("多物品掩码占比", f"{result.object_ratio:.1%}")
    metric_cols[3].metric("总耗时", f"{result.inference_seconds:.2f} s")
    metric_cols[4].metric("计算设备", result.device)
    st.caption(
        f"检测 {result.detection_seconds:.2f}s · DeepLabV3 {result.segmentation_seconds:.2f}s · "
        f"SAM {result.sam_seconds:.2f}s；人物基线占比 {result.person_ratio:.1%}"
    )

    tabs = st.tabs(("多物品叠加", "检测框", "多物品掩码", "人物基线", "逐物品明细"))
    with tabs[0]:
        st.image(
            result.overlay,
            caption="每个检测框对应一个 SAM 掩码；颜色表示检测类别，小物品后绘制以避免被人物区域遮盖",
            use_container_width=True,
        )
    with tabs[1]:
        st.image(result.detection_image, caption="Faster R-CNN 多目标检测结果", use_container_width=True)
    with tabs[2]:
        st.image(result.mask_image, caption="逐物品掩码按类别着色；深色为背景", use_container_width=True)
    with tabs[3]:
        st.image(
            result.person_overlay,
            caption="DeepLabV3 person 人物区域基线，保留用于课程模型对照",
            use_container_width=True,
        )
    with tabs[4]:
        if result.instances:
            rows = [
                {
                    "编号": item.instance_id,
                    "类别": f"{item.label_zh} ({item.label})",
                    "检测置信度": round(item.detection_score, 4),
                    "SAM预测IoU（非实测精度）": round(item.mask_score, 4),
                    "掩码像素": item.pixel_count,
                    "像素占比": f"{item.mask.mean():.2%}",
                }
                for item in result.instances
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
            with st.expander("查看每个目标的独立二值掩码", expanded=True):
                columns = st.columns(min(3, len(result.instances)))
                for index, instance in enumerate(result.instances):
                    with columns[index % len(columns)]:
                        st.image(
                            mask_to_image(instance.mask),
                            caption=(
                                f"#{instance.instance_id} {instance.label_zh} · "
                                f"SAM预测IoU {instance.mask_score:.3f}"
                            ),
                            use_container_width=True,
                        )
        elif result.detections:
            st.info("当前为人物基线模式，没有逐物品 SAM 掩码。切换到 SAM 多物品模式后重新运行。")
        else:
            st.warning("当前阈值下没有保留目标，请降低检测置信度阈值后重试。")
        st.json(result.metadata(), expanded=False)

    png_buffer = io.BytesIO()
    result.overlay.save(png_buffer, format="PNG")
    download_cols = st.columns(3)
    download_cols[0].download_button(
        "下载叠加结果 PNG",
        data=png_buffer.getvalue(),
        file_name=f"{result_name}_overlay.png",
        mime="image/png",
        use_container_width=True,
    )
    download_cols[1].download_button(
        "下载推理数据 JSON",
        data=json.dumps(result.metadata(), ensure_ascii=False, indent=2).encode("utf-8"),
        file_name=f"{result_name}_result.json",
        mime="application/json",
        use_container_width=True,
    )
    download_cols[2].download_button(
        "下载全部结果 ZIP",
        data=result_zip(result, result_name),
        file_name=f"{result_name}_all_results.zip",
        mime="application/zip",
        use_container_width=True,
    )

with st.expander("系统处理流程"):
    st.code(
        "输入图片 → Faster R-CNN 多目标检测与类别筛选 → 类别内NMS\n"
        "           → 每个检测框作为 SAM box prompt → 逐物品掩码与预测IoU\n"
        "           → 大区域先叠加、小物品后叠加 → 类别颜色 + 检测框\n"
        "           → 独立掩码 / 叠加图 / JSON / ZIP 下载；DeepLabV3人物基线同步保留",
        language=None,
    )
