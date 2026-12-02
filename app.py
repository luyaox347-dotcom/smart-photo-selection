from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from src.pipeline import run_selection


st.set_page_config(page_title="SmartPhotoSelection", layout="wide")
st.title("智能选片系统")
st.caption("上传同一场景的照片，结合画质与美学评分生成推荐。")
uploads = st.file_uploader("选择 JPG / PNG 照片", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
col1, col2, col3 = st.columns(3)
with col1:
    use_review = st.checkbox("启用多模态复核（本地模型）", value=False)
with col2:
    show_crops = st.checkbox("生成裁剪建议", value=True)
with col3:
    group_id = st.text_input("场景编号", value="")

if uploads and st.button("开始分析", type="primary"):
    with TemporaryDirectory(prefix="smartphoto-") as temp:
        root = Path(temp)
        paths = []
        labels = {}
        for i, file in enumerate(uploads, 1):
            p = root / f"photo_{i:04d}{Path(file.name).suffix.lower()}"
            p.write_bytes(file.getbuffer())
            paths.append(p)
            labels[p.stem] = file.name
        with st.spinner("正在分析照片…"):
            result = run_selection(paths, output_dir=root / "work", group_id=group_id or None,
                                   review=use_review, suggest_crops=show_crops)
        images = {r["image_id"]: r for r in result["images"] if r.get("image_id")}
        source_names = {r["image_id"]: Path(r["original_path"]).name for r in result["images"] if r.get("image_id")}
        if result["recommendation"]:
            rec = result["recommendation"]
            st.subheader("推荐照片")
            left, right = st.columns([1, 2])
            with left:
                st.image(images[rec["image_id"]]["image_path"], caption=source_names[rec["image_id"]], use_container_width=True)
            with right:
                st.metric("综合分", f"{rec['final_score']:.2f} / 10")
                st.write(f"画质 {rec['quality_score']:.2f} · 美学 {rec['aesthetic_score']:.2f}")
                if rec.get("reason"):
                    st.write("复核理由：" + rec["reason"])
                elif result["review"]:
                    st.info("复核未改变基础排序推荐。")
            rows = [{"排名": r["rank"], "图片": source_names.get(r["image_id"], r["image_id"]),
                     "画质分": r["quality_score"], "美学分": r["aesthetic_score"], "综合分": r["final_score"]}
                    for r in result["ranking"]]
            st.subheader("评分与排名")
            st.dataframe(rows, hide_index=True, use_container_width=True)
            st.subheader("候选照片")
            cols = st.columns(min(4, len(result["ranking"])))
            for i, row in enumerate(result["ranking"]):
                cols[i % len(cols)].image(images[row["image_id"]]["image_path"],
                    caption=f"{source_names[row['image_id']]} · #{row['rank']} · {row['final_score']:.2f}", use_container_width=True)
            if result["crop_suggestions"]:
                st.subheader("裁剪建议（按画质分）")
                crop_rows = [{"图片": source_names.get(r["image_id"], r["image_id"]), "裁剪ID": r.get("crop_id"),
                              "画质分": r.get("quality_score"), "候选路径": r.get("image_path"), "状态": r["status"]}
                             for r in result["crop_suggestions"]]
                st.dataframe(crop_rows, hide_index=True, use_container_width=True)
        else:
            st.error("没有照片同时完成画质和美学评分，无法生成综合排名。")
        for error in result["errors"]:
            st.warning(f"{error.get('stage', '分析')} · {error.get('original_path', error.get('image_id', ''))}: {error['message']}")
        st.caption(f"端到端耗时：{result['elapsed_seconds']:.2f} 秒")
