"""Streamlit page for fashion-specific clothes parsing and overlays."""

import io
import json
from pathlib import Path
import zipfile

import streamlit as st
from PIL import Image, ImageOps

from fashion_vision import (
    CLOTHING_LABELS,
    DEFAULT_CLOTHING_CLASS_IDS,
    load_clothing_model,
    run_clothing_inference,
)
from fashion_vision.visualize import mask_to_image

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

st.set_page_config(page_title="FashionLens · 服装专用分割", layout="wide")
st.markdown(
    """
    <style>
      .stApp { background: #f6f8fb; }
      [data-testid="stHeader"] { background: rgba(246,248,251,.86); }
      .hero { padding: 1.4rem 1.7rem; border: 1px solid #dce4ee;
              border-radius: 18px; background: #fff; margin-bottom: 1rem; }
      .hero-title { color: #0f172a; font-size: 2rem; font-weight: 750; }
      .hero-subtitle { color: #526176; margin-top: .45rem; line-height: 1.7; }
      #MainMenu {visibility: hidden;} footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="hero">
      <div class="hero-title">FashionLens · 服装专用分割</div>
      <div class="hero-subtitle">SegFormer B2 Clothes：上衣、裤子、裙子、连衣裙、鞋帽与包等专用类别<br>
      输出服装语义掩码、连通区域外接框、独立区域掩码和颜色叠加图。</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("服装解析设置")
    device = st.selectbox("计算设备", ("auto", "cpu", "cuda"), index=0)
    selected_class_ids = st.multiselect(
        "保留类别",
        options=list(CLOTHING_LABELS),
        default=list(DEFAULT_CLOTHING_CLASS_IDS),
        format_func=lambda class_id: f"{CLOTHING_LABELS[class_id][1]} · {CLOTHING_LABELS[class_id][0]}",
    )
    min_region_percent = st.slider("最小连通区域占比（%）", 0.0, 0.20, 0.02, 0.01)
    mask_opacity = st.slider("掩码叠加不透明度", 0.10, 0.90, 0.55, 0.05)
    st.caption("首次运行下载约110 MB服装模型权重。默认通过镜像下载，可设置 FASHIONLENS_HF_ENDPOINT 改用官方地址。")
    st.info("外接框来自服装掩码，不是检测器输出；平均类别概率也不是人工标注实测精度。")


@st.cache_resource(show_spinner=False)
def get_clothing_models(device_name: str):
    return load_clothing_model(device_name)


def clothing_result_zip(result) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        images = {
            "clothing_overlay.png": result.overlay,
            "clothing_masks.png": result.mask_image,
            "mask_derived_boxes.png": result.boxes_image,
            "clothing_union.png": result.binary_mask_image,
        }
        for filename, image in images.items():
            image_buffer = io.BytesIO()
            image.save(image_buffer, format="PNG")
            archive.writestr(filename, image_buffer.getvalue())
        for region in result.regions:
            image_buffer = io.BytesIO()
            mask_to_image(region.mask).save(image_buffer, format="PNG")
            archive.writestr(
                f"regions/region_{region.region_id:02d}_{region.label}_mask.png",
                image_buffer.getvalue(),
            )
        archive.writestr(
            "clothing_result.json",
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
    if example_paths:
        selected = st.selectbox("示例图片", example_paths, format_func=lambda path: path.name)
        with Image.open(selected) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image_name = selected.stem
    else:
        st.warning("examples/ 中没有示例，请上传图片。")
else:
    uploaded = st.file_uploader("上传 JPG、PNG 或 WebP 图片", type=("jpg", "jpeg", "png", "webp"))
    if uploaded is not None:
        with Image.open(uploaded) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image_name = Path(uploaded.name).stem

if image is not None:
    st.image(image, caption=f"{image_name} · {image.width}×{image.height}", width=520)

run_clicked = st.button(
    "开始服装分割与结果叠加",
    type="primary",
    disabled=image is None or not selected_class_ids,
    use_container_width=True,
)
if run_clicked and image is not None:
    try:
        with st.spinner("正在运行服装专用模型并生成逐区域掩码……"):
            models = get_clothing_models(device)
            result = run_clothing_inference(
                image,
                models,
                selected_class_ids=selected_class_ids,
                min_region_ratio=min_region_percent / 100,
                mask_opacity=mask_opacity,
            )
        st.session_state["clothing_result_v1"] = result
        st.session_state["clothing_image_name_v1"] = image_name
    except Exception as exc:
        st.error(f"服装解析失败：{exc}")
        st.info("请检查网络与模型缓存，或先运行 python run_clothing.py --help。")

result = st.session_state.get("clothing_result_v1")
if result is not None:
    result_name = st.session_state.get("clothing_image_name_v1", "fashion")
    st.divider()
    st.subheader("服装分析结果")
    metrics = st.columns(5)
    metrics[0].metric("服饰类别", len({region.class_id for region in result.regions}))
    metrics[1].metric("连通区域", len(result.regions))
    metrics[2].metric("服饰覆盖率", f"{result.coverage:.2%}")
    metrics[3].metric("总耗时", f"{result.inference_seconds:.2f} s")
    metrics[4].metric("计算设备", result.device)
    st.caption(f"模型推理 {result.model_seconds:.2f}s；外接框为掩码外接框，连通区域不等同于可靠实例ID。")

    tabs = st.tabs(("服装叠加", "彩色掩码", "掩码外接框", "逐区域明细"))
    with tabs[0]:
        st.image(result.overlay, caption="服装专用类别掩码叠加；不同颜色对应不同服饰类别", use_container_width=True)
    with tabs[1]:
        st.image(result.mask_image, caption="SegFormer服装语义掩码；深色为背景及未选类别", use_container_width=True)
    with tabs[2]:
        st.image(result.boxes_image, caption="连通区域外接框，不是Faster R-CNN检测框", use_container_width=True)
    with tabs[3]:
        if result.regions:
            rows = [
                {
                    "区域": region.region_id,
                    "类别": f"{region.label_zh} ({region.label})",
                    "平均类别概率（非实测精度）": round(region.mean_probability, 4),
                    "掩码像素": region.pixel_count,
                    "像素占比": f"{region.mask.mean():.2%}",
                    "掩码外接框": region.box,
                }
                for region in result.regions
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
            with st.expander("查看每个连通区域的独立二值掩码", expanded=True):
                columns = st.columns(min(3, len(result.regions)))
                for index, region in enumerate(result.regions):
                    with columns[index % len(columns)]:
                        st.image(
                            mask_to_image(region.mask),
                            caption=f"#{region.region_id} {region.label_zh} · {region.pixel_count} px",
                            use_container_width=True,
                        )
        else:
            st.warning("当前设置下没有保留服饰区域，请降低最小区域占比或增加类别。")
        st.json(result.metadata(), expanded=False)

    png_buffer = io.BytesIO()
    result.overlay.save(png_buffer, format="PNG")
    downloads = st.columns(3)
    downloads[0].download_button(
        "下载服装叠加 PNG",
        data=png_buffer.getvalue(),
        file_name=f"{result_name}_clothing_overlay.png",
        mime="image/png",
        use_container_width=True,
    )
    downloads[1].download_button(
        "下载服装数据 JSON",
        data=json.dumps(result.metadata(), ensure_ascii=False, indent=2).encode("utf-8"),
        file_name=f"{result_name}_clothing_result.json",
        mime="application/json",
        use_container_width=True,
    )
    downloads[2].download_button(
        "下载全部服装结果 ZIP",
        data=clothing_result_zip(result),
        file_name=f"{result_name}_clothing_results.zip",
        mime="application/zip",
        use_container_width=True,
    )

with st.expander("服装分支处理流程与边界"):
    st.code(
        "输入图片 → SegFormer B2 Clothes 18类语义解析 → 选择服饰类别\n"
        "           → 每类按8连通区域拆分 → 面积过滤与掩码外接框\n"
        "           → 类别颜色叠加 / 独立区域掩码 / JSON / ZIP",
        language=None,
    )
    st.write(
        "同一类且相互接触的衣服可能合并为一个区域，断开部分也可能拆成多个区域；"
        "因此区域编号不能当作严格实例跟踪ID。模型卡片报告的指标不等于本项目示例上的实测指标。"
    )
