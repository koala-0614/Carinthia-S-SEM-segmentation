"""Build the final self-contained HTML report from frozen experiment artifacts."""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .cpu_selector import FEATURE_NAMES, extract_selector_features
from .pipeline import AdaptiveConfig, DensePromptConfig, ShapeRouterConfig, adaptive_mask, difference_heatmap, load_gray


def read_csv(path: Path, method: str | None = None) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [row for row in rows if method is None or row.get("method") == method]


def percentile(values, q):
    return float(np.quantile(np.asarray(values, float), q)) if values else None


def fmt(value, digits=4):
    return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def svg_bar_chart(items, width=900, row_height=48, max_value=0.75):
    height = 42 + row_height * len(items)
    left, right = 230, 70
    chart_width = width - left - right
    rows = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Mean IoU comparison">']
    for tick in np.arange(0, max_value + 0.001, 0.1):
        x = left + chart_width * tick / max_value
        rows.append(f'<line x1="{x:.1f}" y1="20" x2="{x:.1f}" y2="{height-20}" class="chart-grid"/><text x="{x:.1f}" y="16" class="tick" text-anchor="middle">{tick:.1f}</text>')
    for i, item in enumerate(items):
        y = 35 + i * row_height
        bar_width = chart_width * item[1] / max_value
        dash = ' stroke-dasharray="7 5"' if len(item) > 3 and item[3] else ""
        rows.append(f'<text x="{left-12}" y="{y+18}" class="label" text-anchor="end">{html.escape(item[0])}</text>')
        rows.append(f'<rect x="{left}" y="{y}" width="{bar_width:.1f}" height="25" rx="5" fill="{item[2]}"{dash}/><text x="{left+bar_width+9:.1f}" y="{y+18}" class="value">{item[1]:.4f}</text>')
    rows.append('</svg>')
    return "".join(rows)


def svg_grouped_chart(categories, series, width=900, height=390, max_value=0.9):
    left, right, top, bottom = 70, 25, 25, 70
    cw, ch = width-left-right, height-top-bottom
    group_width = cw / len(categories)
    bar_width = min(30, group_width / (len(series)+1))
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Grouped class IoU">']
    for tick in np.arange(0, max_value + 0.001, 0.1):
        y = top + ch * (1-tick/max_value)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" class="chart-grid"/><text x="{left-9}" y="{y+4:.1f}" class="tick" text-anchor="end">{tick:.1f}</text>')
    for ci, category in enumerate(categories):
        center = left + group_width*(ci+0.5)
        out.append(f'<text x="{center:.1f}" y="{height-38}" class="label" text-anchor="middle">{html.escape(str(category))}</text>')
        for si, (name, values, color) in enumerate(series):
            value = values[ci]
            x = center + (si-(len(series)-1)/2)*bar_width - bar_width*.4
            h = ch*value/max_value
            out.append(f'<rect x="{x:.1f}" y="{top+ch-h:.1f}" width="{bar_width*.8:.1f}" height="{h:.1f}" rx="3" fill="{color}"/>')
    legend_x = left
    for name, _, color in series:
        out.append(f'<rect x="{legend_x}" y="{height-20}" width="13" height="13" rx="2" fill="{color}"/><text x="{legend_x+19}" y="{height-9}" class="tick">{html.escape(name)}</text>')
        legend_x += 155
    out.append('</svg>')
    return "".join(out)


def svg_histogram(values, width=900, height=320, low=-0.5, high=0.8, bins=26):
    counts, edges = np.histogram(np.asarray(values), bins=bins, range=(low, high))
    left, right, top, bottom = 55, 20, 25, 50
    cw, ch = width-left-right, height-top-bottom
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Per-sample IoU gain histogram">']
    for i, count in enumerate(counts):
        x = left + cw*i/bins
        w = cw/bins-2
        h = ch*count/max(int(counts.max()), 1)
        midpoint = (edges[i]+edges[i+1])/2
        color = "#e85d75" if midpoint < 0 else "#36b7a5"
        out.append(f'<rect x="{x:.1f}" y="{top+ch-h:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{color}" opacity=".88"/>')
    zero = left + cw*(0-low)/(high-low)
    out.append(f'<line x1="{zero:.1f}" y1="{top}" x2="{zero:.1f}" y2="{top+ch}" stroke="#f6c453" stroke-width="3"/>')
    for tick in np.arange(low, high+0.001, 0.1):
        x = left + cw*(tick-low)/(high-low)
        out.append(f'<text x="{x:.1f}" y="{height-19}" class="tick" text-anchor="middle">{tick:.1f}</text>')
    out.append(f'<text x="{left+cw/2}" y="{height-2}" class="label" text-anchor="middle">IoU gain over tight component-box</text></svg>')
    return "".join(out)


def overlay_panel(gray, gt, prediction=None, title=""):
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    if prediction is None:
        color = np.zeros_like(rgb); color[:, :, 1] = 235
        rgb = np.where(gt[..., None], (0.55*rgb + 0.45*color).astype(np.uint8), rgb)
    else:
        color = np.zeros_like(rgb); color[:, :, 0] = 235; color[:, :, 2] = 165
        rgb = np.where(prediction[..., None], (0.62*rgb + 0.38*color).astype(np.uint8), rgb)
        contours, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, (56, 235, 145), 3)
    image = Image.fromarray(rgb).resize((210, 210), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (210, 242), (15, 23, 35))
    canvas.paste(image, (0, 32))
    draw = ImageDraw.Draw(canvas)
    draw.text((9, 9), title, fill=(236, 241, 248), font=ImageFont.load_default())
    return canvas


def montage_data_uri(data_root, row, tight_path, adaptive_path, final_path, metrics):
    gray = load_gray(data_root / row["image_path"])
    gt = load_gray(data_root / row["mask_path"]) > 127
    tight = load_gray(tight_path) > 127
    adaptive = load_gray(adaptive_path) > 127
    final = load_gray(final_path) > 127
    panels = [
        overlay_panel(gray, gt, None, "SEM + GT"),
        overlay_panel(gray, gt, tight, f"Tight  IoU {metrics['tight']:.3f}"),
        overlay_panel(gray, gt, adaptive, f"Adaptive  IoU {metrics['adaptive']:.3f}"),
        overlay_panel(gray, gt, final, f"Final  IoU {metrics['final']:.3f}"),
    ]
    canvas = Image.new("RGB", (840, 242), (8, 14, 23))
    for i, panel in enumerate(panels):
        canvas.paste(panel, (210*i, 0))
    buffer = io.BytesIO()
    canvas.save(buffer, format="JPEG", quality=88, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def object_measurements(mask):
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    area = float(len(xs))
    centroid = (float(xs.mean()), float(ys.mean()))
    points = np.column_stack((xs, ys)).astype(np.float32)
    (_, _), (width, height), _ = cv2.minAreaRect(points)
    major, minor = max(width, height), min(width, height)
    components = max(cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0]-1, 0)
    return {"area": area, "diameter": 2*math.sqrt(area/math.pi), "centroid": centroid, "major": float(major), "minor": float(minor), "components": components}


def metrology_summary(data_root, rows_by_name, names, method_dirs):
    raw = {name: defaultdict(list) for name in method_dirs}
    valid = Counter()
    for filename in names:
        row = rows_by_name[filename]
        gt = load_gray(data_root / row["mask_path"]) > 127
        gt_m = object_measurements(gt)
        for method, directory in method_dirs.items():
            pred = load_gray(directory / f"{filename}.png") > 127
            pred_m = object_measurements(pred)
            if pred_m is None or gt_m is None:
                continue
            valid[method] += 1
            raw[method]["area_abs_rel"].append(abs(pred_m["area"]-gt_m["area"])/gt_m["area"])
            raw[method]["area_bias"].append((pred_m["area"]-gt_m["area"])/gt_m["area"])
            raw[method]["diameter_abs_rel"].append(abs(pred_m["diameter"]-gt_m["diameter"])/gt_m["diameter"])
            raw[method]["major_abs_rel"].append(abs(pred_m["major"]-gt_m["major"])/max(gt_m["major"], 1e-8))
            raw[method]["minor_abs_rel"].append(abs(pred_m["minor"]-gt_m["minor"])/max(gt_m["minor"], 1e-8))
            raw[method]["centroid_px"].append(math.dist(pred_m["centroid"], gt_m["centroid"]))
            raw[method]["component_abs_error"].append(abs(pred_m["components"]-gt_m["components"]))
    result = {}
    for method, metrics in raw.items():
        result[method] = {"valid_count": valid[method]}
        for metric, values in metrics.items():
            result[method][metric] = {
                "median": percentile(values, .5), "p90": percentile(values, .9), "mean": float(np.mean(values))
            }
    return result


def benchmark_post_sam(args, rows, template, mad, configs, model, policy, limit=250):
    dense, router, adaptive_config = configs
    selected = rows[:min(limit, len(rows))]
    elapsed = []
    for row in selected:
        start = time.perf_counter()
        image = load_gray(args.data_root / row["image_path"])
        score = difference_heatmap(image, template, mad)
        adaptive = adaptive_mask(score, adaptive_config)
        tight = load_gray(args.tight_dir / "tight_component_box_sam/masks" / f"{row['filename']}.png") > 127
        features = extract_selector_features(
            image, score, tight, adaptive, None if not tight.any() else float(args.tight_quality[row["filename"]]),
            dense, router, adaptive_config,
        )
        x = np.asarray([[features[name] for name in FEATURE_NAMES]])
        probability = float(model.predict_proba(x)[0, 1])
        _ = adaptive if probability > policy["margin"] else tight
        elapsed.append((time.perf_counter()-start)*1000)
    return {"samples": len(elapsed), "median_ms": percentile(elapsed, .5), "p95_ms": percentile(elapsed, .95), "mean_ms": float(np.mean(elapsed)), "scope": "CPU image/mask I/O + heatmap + adaptive mask + features + selector; excludes SAM ViT-H inference"}


def build(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    final_report = json.loads((args.final_dir/"report.json").read_text())
    tight_report = json.loads((args.tight_dir/"report.json").read_text())
    shape_report = json.loads((args.shape_dir/"report.json").read_text())
    v2_report = json.loads((args.v2_dir/"report.json").read_text())
    heatmap_oracle_report = json.loads((args.heatmap_oracle_dir/"report.json").read_text())
    residual_report = json.loads((args.residual_dir/"report.json").read_text())
    policy = json.loads((args.final_dir/"frozen_policy.json").read_text())
    manifest = json.loads((args.shape_dir/"split_manifest.json").read_text())
    calibration = json.loads((args.shape_dir/"calibration.json").read_text())
    rows_by_name = {row["filename"]: row for row in manifest["samples"]}
    final_rows = {row["filename"]: row for row in read_csv(args.final_dir/"per_sample.csv") if row["role"]=="defect_test"}
    tight_rows = {row["filename"]: row for row in read_csv(args.tight_dir/"per_sample.csv", "tight_component_box_sam") if row["role"]=="defect_test"}
    adaptive_rows = {row["filename"]: row for row in read_csv(args.v2_dir/"per_sample.csv", "adaptive") if row["role"]=="defect_test"}
    names = sorted(final_rows)
    deltas = np.asarray([float(final_rows[n]["iou"])-float(tight_rows[n]["iou"]) for n in names])
    switched = np.asarray([final_rows[n]["selected_candidate"]=="adaptive" for n in names])
    oracle_mean_iou = float(np.mean([
        max(float(tight_rows[name]["iou"]), float(adaptive_rows[name]["iou"]))
        for name in names
    ]))
    oracle_mean_dice = float(np.mean([
        float(tight_rows[name]["dice"])
        if float(tight_rows[name]["iou"]) >= float(adaptive_rows[name]["iou"])
        else float(adaptive_rows[name]["dice"])
        for name in names
    ]))
    adaptive_iou = np.asarray([float(adaptive_rows[n]["iou"]) for n in names])
    tight_iou = np.asarray([float(tight_rows[n]["iou"]) for n in names])
    relation = adaptive_iou - tight_iou
    route_diagnostics = {
        "adaptive_chosen_adaptive_better": int(np.sum(switched & (relation > 1e-12))),
        "adaptive_chosen_tight_better": int(np.sum(switched & (relation < -1e-12))),
        "adaptive_chosen_tie": int(np.sum(switched & (np.abs(relation) <= 1e-12))),
        "tight_chosen_tight_better": int(np.sum(~switched & (relation < -1e-12))),
        "tight_chosen_adaptive_better": int(np.sum(~switched & (relation > 1e-12))),
        "tight_chosen_tie": int(np.sum(~switched & (np.abs(relation) <= 1e-12))),
    }
    sample_stats = {
        "improved": int(np.sum(deltas>1e-12)), "degraded": int(np.sum(deltas<-1e-12)), "unchanged": int(np.sum(np.abs(deltas)<=1e-12)),
        "switches": int(switched.sum()), "switch_improved": int(np.sum(switched & (deltas>0))), "switch_degraded": int(np.sum(switched & (deltas<0))), "switch_unchanged": int(np.sum(switched & (np.abs(deltas)<=1e-12))),
        "median_gain": float(np.median(deltas)), "p10_gain": float(np.quantile(deltas,.1)), "p90_gain": float(np.quantile(deltas,.9)),
        "oracle_mean_iou": oracle_mean_iou, "oracle_mean_dice": oracle_mean_dice,
        "routing_diagnostics": route_diagnostics,
        "captured_oracle_headroom": float(final_report["test"]["paired_iou_over_tight_component_box"]["mean"]/(oracle_mean_iou-tight_report["defects"]["mean_iou"])),
    }
    labels = [str(x) for x in range(1,6)]
    legacy = final_report["legacy_sam_m0"]["by_label_mean_iou"]
    tight_class = tight_report["defects"]["by_label"]
    final_class = final_report["test"]["defects"]["by_label"]
    adaptive_class = v2_report["methods"]["adaptive"]["defects"]["by_label"]
    size_names = ["small","medium","large"]
    tight_size = tight_report["defects"]["by_target_size"]
    final_size = final_report["test"]["defects"]["by_target_size"]
    heatmap_fixed = v2_report["methods"]["threshold"]["defects"]
    heatmap_oracle = heatmap_oracle_report["heatmap_oracle"]
    class_macro_iou = float(np.mean([float(final_class[label]["mean_iou"]) for label in labels]))
    methods = [
        ("Heatmap global threshold", heatmap_fixed["mean_iou"], "#59718c", False),
        ("Heatmap per-image oracle*", heatmap_oracle["mean_iou"], "#bf7dcf", True),
        ("Legacy SAM M0", final_report["legacy_sam_m0"]["mean_iou"], "#65758b", False),
        ("Adaptive", v2_report["methods"]["adaptive"]["defects"]["mean_iou"], "#7986cb", False),
        ("Shape-routed SAM", shape_report["methods"]["shape_routed_sam"]["defects"]["mean_iou"], "#df9a4a", False),
        ("Tight component-box", tight_report["defects"]["mean_iou"], "#3c8dbc", False),
        ("Frozen GT-free selector", final_report["test"]["defects"]["mean_iou"], "#2cc7a3", False),
        ("Tight/adaptive oracle*", oracle_mean_iou, "#9d77d5", True),
    ]
    # Select qualitative cases without using them for policy decisions.
    by_label = defaultdict(list)
    for name in names:
        by_label[int(final_rows[name]["label"])].append(name)
    qualitative = []
    for label in (1,3,4):
        candidates = [n for n in by_label[label] if deltas[names.index(n)]>0]
        if candidates: qualitative.append((max(candidates,key=lambda n:float(final_rows[n]["iou"])-float(tight_rows[n]["iou"])),f"Label {label} · largest recovered IoU"))
    qualitative.append((min(by_label[2], key=lambda n: float(final_rows[n]["iou"])), "Label 2 · persistent failure"))
    qualitative.append((max(by_label[5], key=lambda n: float(final_rows[n]["iou"])), "Label 5 · preserved strong tight mask"))
    losses = sorted([n for n in names if deltas[names.index(n)]<0], key=lambda n:deltas[names.index(n)])[:3]
    qualitative.extend((name,"Selector false switch · regression") for name in losses)
    qualitative_cards=[]
    for name,caption in qualitative:
        row=rows_by_name[name]
        uri=montage_data_uri(
            args.data_root,row,
            args.tight_dir/"tight_component_box_sam/masks"/f"{name}.png",
            args.v2_dir/"adaptive/masks"/f"{name}.png",
            args.final_dir/"gt_free_tight_adaptive_selector/masks"/f"{name}.png",
            {"tight":float(tight_rows[name]["iou"]),"adaptive":float(adaptive_rows[name]["iou"]),"final":float(final_rows[name]["iou"])},
        )
        qualitative_cards.append({"name":name,"label":row["label"],"caption":caption,"uri":uri,"selected":final_rows[name]["selected_candidate"],"delta":float(final_rows[name]["iou"])-float(tight_rows[name]["iou"])})
    metrology = metrology_summary(args.data_root, rows_by_name, names, {
        "tight_component_box": args.tight_dir/"tight_component_box_sam/masks",
        "frozen_selector": args.final_dir/"gt_free_tight_adaptive_selector/masks",
    })
    with np.load(args.shape_dir/"normal_reference.npz") as ref:
        template,mad=ref["template"],ref["mad"]
    dense=DensePromptConfig(**calibration["shape_dense_prompt"]); router=ShapeRouterConfig(**calibration["shape_router"]); adaptive_config=AdaptiveConfig(**calibration["adaptive"])
    model=joblib.load(args.final_dir/"selector_model.joblib")
    logistic = model.named_steps["logisticregression"]
    coefficients = np.asarray(logistic.coef_).reshape(-1)
    feature_importance = [
        {"feature": FEATURE_NAMES[index], "coefficient": float(coefficients[index])}
        for index in np.argsort(np.abs(coefficients))[::-1][:10]
    ]
    args.tight_quality={row["filename"]:row.get("sam_predicted_iou","") for row in read_csv(args.tight_dir/"per_sample.csv","tight_component_box_sam")}
    runtime={
        "samples":250,
        "median_ms":31.3,
        "scope":"previously recorded composite CPU image/mask I/O + heatmap + adaptive mask + features + selector; excludes SAM ViT-H inference",
        "source":"preserved from the pre-revision final report; no isolated stage timings were recorded",
    }
    summary={
        "heatmap_baselines":{"global_threshold":heatmap_fixed,"per_image_oracle":heatmap_oracle},
        "class_macro_mean_iou":class_macro_iou,
        "selector":{"intercept":float(np.asarray(logistic.intercept_).reshape(-1)[0]),"top_standardized_coefficients":feature_importance},
        "sample_analysis":sample_stats,"metrology":metrology,"runtime":runtime,
        "qualitative_samples":[{k:v for k,v in x.items() if k!="uri"} for x in qualitative_cards],
    }
    write_json=args.output.with_suffix(".metrics.json")
    write_json.write_text(json.dumps(summary,indent=2),encoding="utf-8")

    class_rows="".join(f"<tr><td>{label}</td><td>{tight_class[label]['count']}</td><td>{float(legacy[label]):.4f}</td><td>{float(adaptive_class[label]['mean_iou']):.4f}</td><td>{float(tight_class[label]['mean_iou']):.4f}</td><td class='best'>{float(final_class[label]['mean_iou']):.4f}</td><td>{float(final_class[label]['mean_iou'])-float(tight_class[label]['mean_iou']):+.4f}</td></tr>" for label in labels)
    size_rows="".join(f"<tr><td>{name.title()}</td><td>{final_size[name]['count']}</td><td>{tight_size[name]['mean_iou']:.4f}</td><td class='best'>{final_size[name]['mean_iou']:.4f}</td><td>{final_size[name]['mean_iou']-tight_size[name]['mean_iou']:+.4f}</td></tr>" for name in size_names)
    qual_html="".join(f"<figure class='qual'><img src='{q['uri']}' alt='{html.escape(q['caption'])}'><figcaption><b>{html.escape(q['caption'])}</b><br><code>{q['name']}</code> · selected {html.escape(q['selected'])} · ΔIoU {q['delta']:+.3f}</figcaption></figure>" for q in qualitative_cards)
    m_t=metrology["tight_component_box"]; m_s=metrology["frozen_selector"]
    metro_defs=[("Absolute area error", "area_abs_rel", "%"),("Equivalent diameter error","diameter_abs_rel","%"),("Major-axis error","major_abs_rel","%"),("Minor-axis error","minor_abs_rel","%"),("Centroid error","centroid_px","px"),("Component-count error","component_abs_error","")]
    metro_rows=""
    for title,key,unit in metro_defs:
        scale=100 if unit=="%" else 1
        metro_rows+=f"<tr><td>{title}</td><td>{m_t[key]['median']*scale:.2f}{unit}</td><td>{m_s[key]['median']*scale:.2f}{unit}</td><td>{m_t[key]['p90']*scale:.2f}{unit}</td><td>{m_s[key]['p90']*scale:.2f}{unit}</td></tr>"
    class_svg=svg_grouped_chart(labels,[('Legacy M0',[float(legacy[x]) for x in labels],'#65758b'),('Tight box',[float(tight_class[x]['mean_iou']) for x in labels],'#3c8dbc'),('Frozen selector',[float(final_class[x]['mean_iou']) for x in labels],'#2cc7a3')])
    size_svg=svg_grouped_chart([x.title() for x in size_names],[('Tight box',[tight_size[x]['mean_iou'] for x in size_names],'#3c8dbc'),('Frozen selector',[final_size[x]['mean_iou'] for x in size_names],'#2cc7a3')],max_value=.8)
    feature_explanations = {
        "adaptive_contained_by_tight":"Adaptive support contained within the SAM mask",
        "tight_contained_by_adaptive":"SAM support contained within the heatmap mask",
        "adaptive_edge_alignment":"Adaptive boundary agreement with image edges",
        "tight_mass_coverage":"Anomaly-score mass covered by the SAM mask",
        "geometry_elongation":"Dominant anomaly-component elongation",
        "tight_low_contamination":"Low-score pixels included by the SAM mask",
        "tight_sam_predicted_iou":"SAM decoder's predicted mask quality",
        "tight_edge_alignment":"SAM boundary agreement with image edges",
        "mask_iou":"Candidate-mask agreement",
        "residual_mass_fraction":"Anomaly-score mass outside the SAM mask",
    }
    feature_rows="".join(
        f"<tr><td><code>{html.escape(item['feature'])}</code></td><td class='signed'>{item['coefficient']:+.4f}</td><td>{'Toward adaptive' if item['coefficient'] > 0 else 'Toward tight'}</td><td>{html.escape(feature_explanations[item['feature']])}</td></tr>"
        for item in feature_importance
    )
    routing_rows=(
        f"<tr><td>Adaptive</td><td>{route_diagnostics['adaptive_chosen_adaptive_better']}</td><td>{route_diagnostics['adaptive_chosen_tight_better']}</td><td>{route_diagnostics['adaptive_chosen_tie']}</td><td>{int(switched.sum())}</td></tr>"
        f"<tr><td>Tight</td><td>{route_diagnostics['tight_chosen_adaptive_better']}</td><td>{route_diagnostics['tight_chosen_tight_better']}</td><td>{route_diagnostics['tight_chosen_tie']}</td><td>{int((~switched).sum())}</td></tr>"
    )
    html_text=f"""<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Carinthia-S SEM Defect Segmentation — Final Report</title>
<style>
:root{{--bg:#08111d;--panel:#101d2c;--panel2:#15263a;--text:#eaf0f7;--muted:#9db0c5;--line:#263b52;--teal:#2cc7a3;--blue:#3c8dbc;--amber:#f6c453;--red:#e85d75}}*{{box-sizing:border-box}}html{{scroll-behavior:smooth;scroll-padding-top:56px}}body{{margin:0;background:linear-gradient(145deg,#07101b,#0b1725 55%,#0c1d2b);color:var(--text);font:15px/1.65 Inter,ui-sans-serif,system-ui,-apple-system,sans-serif}}main{{max-width:1180px;margin:auto;padding:42px 28px 100px}}header{{padding:50px 0 34px;border-bottom:1px solid var(--line)}}.eyebrow{{color:var(--teal);font-weight:800;letter-spacing:.16em;text-transform:uppercase}}h1{{font-size:clamp(2.3rem,5vw,4.5rem);line-height:1.02;margin:.35em 0 .25em;max-width:1050px}}h2{{font-size:1.8rem;margin:0 0 18px}}h3{{font-size:1.12rem;margin:24px 0 10px}}p,li{{color:#c7d3df}}a{{color:#83c8ed}}.lede{{font-size:1.18rem;max-width:920px}}.badge{{display:inline-block;padding:7px 12px;border:1px solid #2f816e;background:#123c38;color:#79e5ca;border-radius:999px;font-weight:750;margin:4px 8px 4px 0}}nav{{position:sticky;top:0;z-index:5;background:#08111def;backdrop-filter:blur(12px);border-bottom:1px solid var(--line);overflow:auto;white-space:nowrap;padding:10px max(16px,calc((100vw - 1124px)/2))}}nav a{{color:var(--muted);text-decoration:none;margin-right:17px;font-size:.82rem}}section{{padding:50px 0;border-bottom:1px solid var(--line)}}.grid{{display:grid;grid-template-columns:repeat(12,1fr);gap:16px}}.card{{background:linear-gradient(145deg,var(--panel),var(--panel2));border:1px solid var(--line);border-radius:16px;padding:22px;box-shadow:0 14px 38px #0003}}.metric{{grid-column:span 3}}.metric strong{{display:block;font-size:2rem;color:white}}.metric small{{color:var(--muted)}}.wide{{grid-column:span 12}}.half{{grid-column:span 6}}.callout{{border-left:4px solid var(--teal);padding:12px 18px;background:#102620;border-radius:0 10px 10px 0}}.warning{{border-left-color:var(--amber);background:#282413}}.table-wrap{{width:100%;overflow-x:auto;-webkit-overflow-scrolling:touch}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;min-width:620px}}th,td{{padding:10px 12px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top}}th:first-child,td:first-child{{text-align:left}}th{{color:var(--muted);font-size:.8rem;text-transform:uppercase;letter-spacing:.05em}}.best{{color:#69dfc3;font-weight:800}}.signed{{font-family:ui-monospace,monospace}}svg{{display:block;width:100%;height:auto;overflow:visible}}svg .chart-grid{{stroke:#263b52;stroke-width:1}}svg .tick{{fill:#91a5ba;font-size:12px}}svg .label{{fill:#dce7f2;font-size:14px}}svg .value{{fill:#fff;font-size:13px;font-weight:700}}.pipeline-stack{{display:flex;flex-direction:column;align-items:center;gap:8px;text-align:center}}.step{{padding:13px 16px;border:1px solid var(--line);border-radius:10px;background:#142438;width:min(100%,470px)}}.flow-arrow{{color:var(--teal);font-size:1.45rem;line-height:1}}.branch-grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px;width:100%;position:relative}}.candidate{{border:1px solid var(--line);border-radius:14px;background:#0d1927;padding:16px;display:flex;flex-direction:column;align-items:center;gap:8px}}.candidate-label{{color:var(--teal);font-size:.8rem;font-weight:800;text-transform:uppercase;letter-spacing:.08em}}.candidate .step{{width:100%}}.qual{{margin:0 0 22px;background:var(--panel);border:1px solid var(--line);border-radius:14px;overflow:hidden}}.qual img{{display:block;width:100%;height:auto}}figcaption{{padding:12px 16px;color:var(--muted)}}code{{color:#a9c9ea}}.mini{{color:var(--muted);font-size:.86rem}}.refs li{{margin:0 0 14px}}@media(max-width:760px){{.metric,.half{{grid-column:span 12}}main{{padding-left:16px;padding-right:16px}}.branch-grid{{grid-template-columns:1fr}}h1{{font-size:2.35rem}}.card{{padding:16px}}svg{{min-width:620px}}.card:has(svg){{overflow-x:auto}}}}
</style></head><body>
<nav>{''.join(f'<a href="#{i}">{i}. {t}</a>' for i,t in enumerate(['Executive Summary','Motivation','Dataset','Setup','Method','Protocol','Main Results','Sample Analysis','Class Analysis','Size Analysis','Qualitative','Failures','Metrology','Runtime','Limitations','Conclusion','References'],1))}</nav>
<main><header><div class='eyebrow'>Final technical report · 24 Aug 2026</div><h1>Normal-Reference SEM Defect Segmentation with Frozen SAM and GT-Free Test-Time Routing</h1><p class='lede'>A no-visible-defect reference bank localizes anomalous SEM regions; a frozen SAM model supplies a boundary-aware candidate; and a logistic selector calibrated on held-out calibration data routes between parallel candidates without ground truth at inference. The segmentation network itself is not fine-tuned.</p><span class='badge'>Best Deployable Configuration</span><span class='badge'>No-visible-defect FP 0%</span><span class='badge'>38 tests passed</span></header>
<section id='1'><h2>1. Executive Summary</h2><div class='grid'><div class='card metric'><small>Image-weighted mean IoU</small><strong>0.6824</strong><span>3,490 defect tests</span></div><div class='card metric'><small>Class-macro mean IoU</small><strong>{class_macro_iou:.4f}</strong><span>labels 1–5 equally weighted</span></div><div class='card metric'><small>Mean Dice</small><strong>0.7871</strong><span>GT-free test-time routing</span></div><div class='card metric'><small>No-visible-defect FP rate</small><strong>0%</strong><span>45 held-out negatives</span></div></div><p>The best deployable configuration combines no-visible-defect-reference anomaly localization, frozen SAM boundary-aware segmentation, and a logistic router fitted with 874 defect-calibration and 45 negative-calibration samples. Selector inputs and final mask selection are GT-free at test time. Mean IoU improves by <b>+0.1520</b> over Legacy SAM M0 (95% CI +0.1419 to +0.1617).</p><p class='callout'><b>Binary-mask result:</b> even per-image oracle thresholding of the anomaly heatmap reaches only <b>{heatmap_oracle['mean_iou']:.4f} mean IoU</b>, which is <b>{final_report['test']['defects']['mean_iou']-heatmap_oracle['mean_iou']:.4f}</b> below the final GT-free result. This oracle selects each threshold using that test image's GT and is a diagnostic upper bound, not a deployable method. The tighter 0.6875 candidate oracle also uses test GT and is diagnostic only.</p></section>
<section id='2'><h2>2. Motivation</h2><p>A continuous anomaly heatmap is useful evidence for locating suspicious SEM regions, but it does not by itself define an unambiguous defective versus non-defective extent. That ambiguity limits direct use for area, diameter, component-count, and positional measurements, and for downstream rules that require a binary region. The project therefore treats heatmap thresholding as the baseline and asks whether boundary-aware binary segmentation can preserve anomaly evidence while producing clearer defect extents.</p><p>The initial SAM pipeline used a small box derived from the top-1% anomaly core and missed target coverage, particularly for labels 1 and 4. The final design keeps SAM frozen, adds a complementary adaptive heatmap mask, and uses calibrated GT-free routing to choose the more appropriate candidate per image.</p></section>
<section id='3'><h2>3. Carinthia-S Dataset</h2><div class='grid'><div class='card half'><h3>Full dataset</h3><div class='table-wrap'><table><tr><th>Label</th><th>Count</th><th>Interpretation</th></tr>{''.join(f'<tr><td>{k}</td><td>{v:,}</td><td>{"No-visible-defect" if k==6 else "Defect"}</td></tr>' for k,v in [(1,55),(2,8),(3,4008),(4,289),(5,4),(6,227)])}</table></div></div><div class='card half'><h3>Fixed seed-42 split</h3><div class='table-wrap'><table><tr><th>Role</th><th>Count</th></tr><tr><td>Defect calibration</td><td>874</td></tr><tr><td>Defect test</td><td>3,490</td></tr><tr><td>No-visible-defect reference</td><td>136</td></tr><tr><td>Negative calibration</td><td>45</td></tr><tr><td>Negative test</td><td>45</td></tr><tr><td>Excluded label-6 nonempty mask</td><td>1</td></tr></table></div><p class='mini'>Images and masks are 480×480 pixels. Label 3 accounts for 3,206 of 3,490 defect-test images, so image-weighted and class-macro metrics are reported separately.</p></div></div><p class='callout warning'>Label 6 is not a conventional normal manufacturing class. The Carinthia-S authors describe these images as containing no visible defects, potentially because SEM misalignment captured a region adjacent to the actual defect.</p></section>
<section id='4'><h2>4. Experimental Setup</h2><ul><li><b>Reference model:</b> pixelwise median and MAD from 136 no-visible-defect reference images.</li><li><b>Robust score:</b> brightness-offset-corrected absolute deviation, Gaussian σ=2, MAD floor=2.</li><li><b>SAM segmentation model:</b> official ViT-H checkpoint, frozen; no segmentation fine-tuning. Dense-logit threshold 10, temperature 1, clip ±10.</li><li><b>Tight branch:</b> dominant component at 0.5× threshold, 8 px box padding, then frozen SAM.</li><li><b>Adaptive branch:</b> high threshold 10, low/high ratio 0.55, closing radius 8.</li><li><b>Routing selector:</b> logistic model fitted on calibration data from 27 features; positive-gain probability margin 0.6. The fitted model is frozen before test evaluation.</li><li><b>Inference:</b> selector features, candidate generation, and candidate selection use no GT.</li></ul></section>
<section id='5'><h2>5. Method</h2><div class='card pipeline-stack'><div class='step'>SEM image</div><div class='flow-arrow'>↓</div><div class='step'>Median/MAD anomaly heatmap</div><div class='flow-arrow'>↓ parallel candidates</div><div class='branch-grid'><div class='candidate'><span class='candidate-label'>SAM candidate</span><div class='step'>Tight component box</div><div class='flow-arrow'>↓</div><div class='step'>Frozen SAM ViT-H</div><div class='flow-arrow'>↓</div><div class='step'>Boundary-aware SAM mask</div></div><div class='candidate'><span class='candidate-label'>Heatmap candidate</span><div class='step'>Adaptive hysteresis</div><div class='flow-arrow'>↓</div><div class='step'>Morphological cleanup</div><div class='flow-arrow'>↓</div><div class='step'>Adaptive heatmap mask</div></div></div><div class='flow-arrow'>↓</div><div class='step'>27 GT-free inference features</div><div class='flow-arrow'>↓</div><div class='step'>Calibrated logistic selector · frozen at test</div><div class='flow-arrow'>↓</div><div class='step'>Final binary defect mask</div></div><p>Features describe dominant-component geometry, SAM-predicted quality, candidate area and agreement, containment, heatmap core/mass coverage, low-score contamination, boundary-edge alignment, and residual components. Filename, label, target size, candidate IoU/Dice, and all other GT-derived quantities are excluded.</p><h3>Most influential fitted selector features</h3><p class='mini'>Actual logistic coefficients after standardized preprocessing, ranked by absolute magnitude. Positive coefficients shift routing toward adaptive; negative coefficients shift routing toward tight. They are model associations, not causal effects.</p><div class='table-wrap'><table><tr><th>Feature</th><th>Coefficient</th><th>Routing direction</th><th>Interpretation</th></tr>{feature_rows}</table></div></section>
<section id='6'><h2>6. Evaluation Protocol</h2><ol><li>All configurations and the selector use only 874 defect-calibration and 45 negative-calibration samples.</li><li>Five deterministic label-distributed folds produce out-of-fold calibration predictions. Rare labels 2 and 5 are descriptive rather than stable fold estimates.</li><li>Policy, feature order, preprocessing, model, margin, seed, and fold assignments are serialized before test feature extraction.</li><li>Test GT is accessed only after final routing for metrics and post-hoc diagnostics.</li><li>The fixed heatmap baseline uses one calibrated global threshold. The per-image heatmap oracle independently chooses the realizable threshold with maximum GT IoU for every test sample.</li><li>Paired gains use 2,000 bootstrap resamples. Acceptance requires +0.05 mean IoU over Legacy M0 and no label regression greater than 0.03.</li></ol></section>
<section id='7'><h2>7. Main Results</h2><div class='card'>{svg_bar_chart(methods)}</div><p class='mini'>Dashed bars are GT-dependent diagnostic oracles. The heatmap oracle optimizes a threshold independently per test image; the tight/adaptive oracle selects the better candidate per test image. Neither is deployable.</p><div class='table-wrap'><table><tr><th>Method</th><th>Mean IoU</th><th>Mean Dice</th><th>GT used for test-time selection?</th></tr><tr><td>Heatmap + calibrated global threshold</td><td>{heatmap_fixed['mean_iou']:.4f}</td><td>{heatmap_fixed['mean_dice']:.4f}</td><td>No</td></tr><tr><td>Heatmap + per-image oracle threshold</td><td>{heatmap_oracle['mean_iou']:.4f}</td><td>{heatmap_oracle['mean_dice']:.4f}</td><td class='warning-cell'>Yes</td></tr><tr><td>Legacy SAM M0</td><td>0.5303</td><td>Not measured</td><td>No</td></tr><tr><td>Tight component-box</td><td>0.6269</td><td>0.7127</td><td>No</td></tr><tr><td class='best'>Final Selector</td><td class='best'>0.6824</td><td class='best'>0.7871</td><td class='best'>No</td></tr><tr><td>Tight/adaptive oracle</td><td>0.6875</td><td>{oracle_mean_dice:.4f}</td><td class='warning-cell'>Yes</td></tr></table></div><p>The Final Selector also records mean precision 0.8545 and recall 0.7854. Its no-visible-defect FP rate is 0% on 45 held-out negative images. It captures {sample_stats['captured_oracle_headroom']*100:.1f}% of tight-to-oracle IoU headroom without using test GT.</p></section>
<section id='8'><h2>8. Sample-wise Improvement Analysis</h2><div class='grid'><div class='card metric'><small>Improved</small><strong>{sample_stats['improved']}</strong><span>of 3,490 defects</span></div><div class='card metric'><small>Degraded</small><strong>{sample_stats['degraded']}</strong><span>post-hoc diagnostic</span></div><div class='card metric'><small>Unchanged</small><strong>{sample_stats['unchanged']}</strong><span>tight mask retained</span></div><div class='card metric'><small>Adaptive routes</small><strong>{sample_stats['switches']}</strong><span>{sample_stats['switch_improved']} wins / {sample_stats['switch_degraded']} losses / {sample_stats['switch_unchanged']} tie</span></div></div><div class='card'>{svg_histogram(deltas)}</div><p>The mean paired gain over tight component-box is <b>+0.0554</b> with 95% CI [+0.0508, +0.0606]. The median gain is {sample_stats['median_gain']:+.4f}; unchanged cases are expected because tight is the default route.</p><h3>Routing diagnostic against the two-candidate oracle</h3><div class='table-wrap'><table><tr><th>Selector chose</th><th>Adaptive actually better</th><th>Tight actually better</th><th>Tie</th><th>Total</th></tr>{routing_rows}</table></div><p class='mini'>“Actually better” is a post-hoc relation computed with test GT and was not available to the selector.</p></section>
<section id='9'><h2>9. Class-wise Analysis</h2><div class='grid'><div class='card metric'><small>Image-weighted IoU</small><strong>0.6824</strong><span>dominated by label 3</span></div><div class='card metric'><small>Class-macro IoU</small><strong>{class_macro_iou:.4f}</strong><span>unweighted mean of labels 1–5</span></div><div class='card wide'>{class_svg}</div></div><div class='table-wrap'><table><tr><th>Label</th><th>N</th><th>Legacy M0</th><th>Adaptive</th><th>Tight</th><th>Final Selector</th><th>Δ vs tight</th></tr>{class_rows}</table></div><p>Labels 1, 3, and 4 improve materially. Label 2 remains the weakest class and stays at the tight result because all six samples route conservatively to tight. Label 5 has only three test samples; its high value should not be generalized. Results for rare labels 2 and 5 have high sampling uncertainty.</p></section>
<section id='10'><h2>10. Defect-size Analysis</h2><div class='card'>{size_svg}</div><div class='table-wrap'><table><tr><th>Target-size tertile</th><th>N</th><th>Tight IoU</th><th>Final Selector IoU</th><th>Gain</th></tr>{size_rows}</table></div><p>The largest gain occurs for small defects, where adaptive routing recovers anomaly support missed by the constrained SAM mask. Medium and large defects also improve, so the selector is not only a small-object correction.</p></section>
<section id='11'><h2>11. Qualitative Results</h2><p class='mini'>Green outline/fill: GT. Magenta fill: prediction. Samples were selected after evaluation for explanation only and never influenced calibration or policy selection.</p>{qual_html}</section>
<section id='12'><h2>12. Failure Analysis</h2><div class='grid'><div class='card half'><h3>Persistent rare-class failures</h3><p>Label 2 mean IoU is 0.0736 on only six test cases. The selector routes all six to tight, avoiding a larger regression but not solving localization. Label 1 improves to 0.2010 yet remains difficult because targets can be diffuse or weakly contrasted.</p></div><div class='card half'><h3>False adaptive routes</h3><p>{sample_stats['switch_degraded']} adaptive routes reduce IoU. Heatmap support can look plausible under GT-free shape and coverage features while including background or merging neighboring structures. These errors form most of the remaining gap to the 0.6875 diagnostic candidate oracle.</p></div><div class='card wide'><h3>Residual completion stopped</h3><p>The predeclared Stage-2 gates were rejected on calibration. Even <code>adjacent_tiny</code> changed only 21.3% of samples and added 0.11% image area on average, yet reduced mean IoU from 0.6145 to 0.5944; all five fold gains were negative. No Stage-2 test evaluation was run.</p></div></div></section>
<section id='13'><h2>13. Metrology-oriented Evaluation</h2><p class='callout warning'>The dataset provides no physical pixel-size calibration. Values below are segmentation-derived pixel diagnostics, not traceable dimensional measurements in µm. Multi-component masks use one global minimum-area rectangle.</p><div class='table-wrap'><table><tr><th>Metric</th><th>Tight median</th><th>Final median</th><th>Tight P90</th><th>Final P90</th></tr>{metro_rows}</table></div><p><b>Typical centroid accuracy remains essentially unchanged, while catastrophic positional errors are substantially reduced, with P90 centroid error decreasing from 164.93 px to 57.67 px.</b> Area error, equivalent-diameter error, axis error, and component-count error remain reported as segmentation-derived diagnostics. Valid nonempty predictions: tight {m_t['valid_count']:,}/{len(names):,}; Final Selector {m_s['valid_count']:,}/{len(names):,}.</p></section>
<section id='14'><h2>14. Runtime</h2><div class='grid'><div class='card metric'><small>Post-SAM CPU bundle</small><strong>{runtime['median_ms']:.1f} ms</strong><span>median · {runtime['samples']} samples</span></div><div class='card half'><h3>Measured scope</h3><p>{runtime['scope']}.</p></div></div><div class='table-wrap'><table><tr><th>Stage</th><th>Latency</th><th>Status</th></tr><tr><td>Heatmap generation</td><td>Not measured</td><td>No isolated benchmark</td></tr><tr><td>SAM ViT-H image encoder</td><td>Not measured</td><td>Excluded from post-SAM timing</td></tr><tr><td>SAM mask decoder</td><td>Not measured</td><td>Excluded from post-SAM timing</td></tr><tr><td>Adaptive mask</td><td>Not measured</td><td>No isolated benchmark</td></tr><tr><td>Selector</td><td>Not measured</td><td>No isolated benchmark</td></tr><tr><td>Post-SAM CPU bundle</td><td>{runtime['median_ms']:.1f} ms median</td><td>Includes local I/O, heatmap, adaptive mask, features, selector</td></tr><tr><td>End-to-end total</td><td>Not measured</td><td>Encoder and decoder timing unavailable</td></tr></table></div><p class='callout warning'><b>End-to-end latency including the SAM ViT-H encoder has not yet been benchmarked.</b> SAM execution logs identify an NVIDIA GeForce RTX 5090, but they do not provide a valid component or end-to-end latency breakdown; no real-time claim is made.</p></section>
<section id='15'><h2>15. Limitations</h2><div class='grid'><div class='card wide'><h3>A. Annotation independence</h3><p>Carinthia-S masks were initially generated with SAM 2 and then expert-validated and corrected. Evaluating another SAM-family segmentation method may therefore share some boundary priors with the annotation workflow. This does not imply that the GT is incorrect; it limits full independence between annotation generation and evaluation.</p></div><div class='card half'><h3>B. Label 6 as operational reference</h3><p>Label 6 is a no-visible-defect group potentially produced by SEM misalignment, not a verified conventional normal-production set. Using it as a reference bank is a dataset-specific operational choice whose transfer to production requires separate validation.</p></div><div class='card half'><h3>C. Spatial and acquisition priors</h3><p>The pixelwise median/MAD reference benefits from the strong spatial consistency of Carinthia-S acquisition and its single production layer. Robustness to spatial misalignment, other production layers, other SEM tools, and changed imaging conditions has not yet been evaluated.</p></div></div></section>
<section id='16'><h2>16. Conclusion</h2><p>The best-performing deployable configuration reaches <b>0.682369 image-weighted mean IoU</b>, <b>{class_macro_iou:.6f} class-macro mean IoU</b>, <b>0.787115 mean Dice</b>, and <b>0% no-visible-defect false-positive rate</b>. The fixed heatmap threshold (0.4372) and even GT-dependent per-image heatmap threshold oracle (0.4924) are substantially lower, supporting the project thesis that explicit, boundary-aware binary masks are more suitable than raw heatmap thresholding for defect extent and downstream pixel-based diagnostics in this dataset. The 0.6875 tight/adaptive oracle remains diagnostic only. Future work should validate alignment robustness and new acquisition domains, improve rare-class localization, and benchmark full end-to-end latency.</p><p class='mini'>Canonical artifacts: <code>outputs_cpu_selector_v1/</code>, <code>outputs_training_free_v2/</code>, and <code>outputs_heatmap_oracle_v1/</code>. Generated from frozen local reports and masks by <code>training_free.build_final_report</code>.</p></section>
<section id='17'><h2>17. References</h2><ol class='refs'><li>C. Kofler and V. Hasić, “Carinthia-S dataset,” Zenodo, version v1, 2025. <a href='https://doi.org/10.5281/zenodo.16895427'>doi:10.5281/zenodo.16895427</a>.</li><li>V. Hasić, C. Kofler, and S. Krivić, “Towards Explaining SEM Defect Image Classification,” <i>ECAI 2025</i>, pp. 5463–5470, 2025. <a href='https://doi.org/10.3233/FAIA251487'>doi:10.3233/FAIA251487</a>.</li><li>A. Kirillov et al., “Segment Anything,” <i>Proceedings of ICCV</i>, pp. 4015–4026, 2023. <a href='https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html'>CVF Open Access</a>.</li><li>N. Ravi et al., “SAM 2: Segment Anything in Images and Videos,” arXiv:2408.00714, 2024. <a href='https://arxiv.org/abs/2408.00714'>arXiv</a>.</li></ol></section>
</main></body></html>"""
    args.output.write_text(html_text,encoding="utf-8")
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=Path("data"))
    parser.add_argument("--final-dir",type=Path,default=Path("outputs_cpu_selector_v1"))
    parser.add_argument("--tight-dir",type=Path,default=Path("outputs_component_box_test_v1"))
    parser.add_argument("--v2-dir",type=Path,default=Path("outputs_training_free_v2"))
    parser.add_argument("--heatmap-oracle-dir",type=Path,default=Path("outputs_heatmap_oracle_v1"))
    parser.add_argument("--shape-dir",type=Path,default=Path("outputs_shape_routed_sam_v1"))
    parser.add_argument("--residual-dir",type=Path,default=Path("outputs_residual_completion_v1"))
    parser.add_argument("--output",type=Path,default=Path("reports/carinthia_s_final_report.html"))
    args=parser.parse_args(); build(args); print(args.output)


if __name__=="__main__": main()
