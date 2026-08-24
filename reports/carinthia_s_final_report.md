# Carinthia-S SEM Defect Segmentation — Report Guide

이 문서는 [carinthia_s_final_report.html](carinthia_s_final_report.html)의 연구적 주장, 파이프라인 구조, 수치 출처와 해석 범위를 설명한다. HTML은 결과 파일에서 다시 생성 가능한 self-contained 보고서이며, 정성 예시 이미지는 base64로 내부에 포함되어 있다.

## 1. 연구 질문

Anomaly heatmap과 산업적 defect mask는 역할이 다르다.

- Heatmap은 각 픽셀의 이상 정도를 연속값으로 나타내므로 의심 영역을 찾는 데 유용하다.
- Threshold를 정하기 전에는 defect/non-defect 영역이 명시적으로 구분되지 않는다.
- 면적, 등가 직경, component count, centroid 계측과 rule-based 의사결정에는 명확한 binary extent가 필요하다.

따라서 이 보고서의 핵심 비교는 단순 SAM candidate끼리의 비교가 아니라, **heatmap thresholding이 제공할 수 있는 binary mask와 최종 boundary-aware segmentation의 비교**다.

## 2. 과학적 포지셔닝

최종 방법은 외부 benchmark 전체에서 가장 우수하다고 주장하지 않는다. 검증 범위는 고정된 Carinthia-S split과 프로젝트 내부 후보군이다. 0.6824는 이 범위에서 확인된 **Best Deployable Configuration**의 image-weighted test mean IoU다.

전체 시스템을 완전히 training-free라고 부르지 않는다.

- SAM segmentation network: frozen, segmentation fine-tuning 없음
- Logistic routing selector: 874 defect-calibration + 45 negative-calibration sample로 fit
- Selector inference features: GT-free
- Test-time candidate generation and routing: GT-free

## 3. Dataset과 Label 6

Carinthia-S는 480×480 SEM image와 binary mask를 제공한다. 고정 split은 다음과 같다.

| Role | Count |
|---|---:|
| Defect calibration | 874 |
| Defect test | 3,490 |
| No-visible-defect reference | 136 |
| Negative calibration | 45 |
| Negative test | 45 |
| Excluded label-6 nonempty mask | 1 |

Label 6은 conventional normal manufacturing class가 아니라 **No-visible-defect**로 표기한다. Dataset 저자 설명에 따르면 SEM misalignment로 실제 defect 인접 영역이 촬영되어 visible defect가 보이지 않을 수 있다. Label 6을 reference bank로 사용하는 것은 Carinthia-S에 특화된 operational choice다.

Defect test에서 label 3이 3,206/3,490개를 차지하므로 overall image-weighted mean과 class-macro mean을 구분한다.

## 4. Pipeline

~~~text
SEM image
   ↓
Pixelwise median/MAD anomaly heatmap
   ├── Tight component box → Frozen SAM ViT-H → SAM candidate
   └── Adaptive hysteresis + cleanup       → Heatmap candidate
                              ↓
                 27 GT-free inference features
                              ↓
             Calibrated logistic selector (frozen at test)
                              ↓
                    Final binary defect mask
~~~

Tight/SAM branch는 anomaly component에서 만든 box로 SAM을 prompt하여 boundary-aware mask를 얻는다. Adaptive branch는 heatmap support를 hysteresis와 morphology로 직접 binary mask로 변환한다. Selector는 candidate agreement, containment, anomaly-mass coverage, edge alignment, geometry 등 27개 feature로 어느 candidate를 쓸지 결정한다.

Filename, label, target size, candidate IoU/Dice 등 GT 또는 dataset identity를 드러내는 값은 selector input에서 제외된다.

## 5. Main Results

| Method | Mean IoU | Mean Dice | GT used for test-time selection? |
|---|---:|---:|:---:|
| Heatmap + calibrated global threshold | 0.4372 | 0.5942 | No |
| Heatmap + per-image oracle threshold | 0.4924 | 0.6473 | Yes |
| Legacy SAM M0 | 0.5303 | Not measured | No |
| Tight component-box | 0.6269 | 0.7127 | No |
| Final Selector | **0.6824** | **0.7871** | No |
| Tight/adaptive oracle | 0.6875 | 0.7923 | Yes |

Per-image heatmap oracle은 각 test sample에서 모든 realizable threshold 중 GT IoU가 가장 높은 threshold를 고르는 diagnostic upper bound다. 실제 배포에서는 GT가 없으므로 사용할 수 없다.

- Final Selector − fixed heatmap threshold: +0.2452 mean IoU
- Final Selector − per-image heatmap oracle: +0.1900 mean IoU
- Final Selector − Tight component-box: +0.0554 mean IoU
- Final Selector − Legacy SAM M0: +0.1520 mean IoU

이 test set에서는 test GT로 threshold를 image별 최적화해도 heatmap threshold mask가 최종 GT-free 결과보다 크게 낮다. Heatmap은 localization과 routing evidence로 계속 사용하되, 최종 defect extent에는 boundary-aware binary segmentation이 더 적합하다는 증거다.

## 6. Image-weighted와 class-macro

- Image-weighted mean IoU: 0.6824
- Class-macro mean IoU: 0.5298

| Label | Test N | Final mean IoU |
|---|---:|---:|
| 1 | 44 | 0.2010 |
| 2 | 6 | 0.0736 |
| 3 | 3,206 | 0.6777 |
| 4 | 231 | 0.8525 |
| 5 | 3 | 0.8442 |

Label 2와 5는 표본 수가 매우 적어 불확실성이 크다. Label 5의 높은 IoU를 일반화해서는 안 된다.

## 7. Selector 해석

아래 값은 저장된 logistic model의 standardized feature coefficient이며, 절댓값 순 Top 10이다. 양수는 adaptive route 방향, 음수는 tight route 방향의 association이다.

| Feature | Coefficient |
|---|---:|
| adaptive_contained_by_tight | +2.8028 |
| tight_contained_by_adaptive | -1.9317 |
| adaptive_edge_alignment | +1.8373 |
| tight_mass_coverage | -1.6444 |
| geometry_elongation | +1.6098 |
| tight_low_contamination | -1.5456 |
| tight_sam_predicted_iou | -1.4333 |
| tight_edge_alignment | -1.1987 |
| mask_iou | +1.0673 |
| residual_mass_fraction | +1.0323 |

이 계수는 feature scale과 correlation의 영향을 받으므로 causal importance로 해석하지 않는다.

| Selector chose | Adaptive better | Tight better | Tie | Total |
|---|---:|---:|---:|---:|
| Adaptive | 699 | 63 | 1 | 763 |
| Tight | 131 | 2,585 | 11 | 2,727 |

“Better” 관계는 routing 이후 GT로 계산한 post-hoc 분석이다. Final Selector는 tight-to-oracle headroom의 91.5%를 회수한다.

## 8. Metrology 해석

Dataset에 physical pixel-size calibration이 없으므로 모든 값은 pixel-domain segmentation diagnostic이다. µm 단위의 traceable measurement로 해석할 수 없다.

Centroid error median은 2.00 → 2.02 px로 사실상 유지되지만, P90은 164.93 → 57.67 px로 감소한다. 따라서 typical centroid accuracy는 유지되고 catastrophic positional error가 크게 감소했다고 해석한다. Area, equivalent diameter, major/minor axis, component count 결과는 HTML에 보존했다.

## 9. Runtime

기존 post-SAM composite CPU benchmark median 31.3 ms를 보존했다. 이 값은 local image/mask I/O, heatmap, adaptive mask, features, selector를 포함하지만 SAM ViT-H inference는 포함하지 않는다.

Heatmap generation, SAM image encoder, SAM mask decoder, adaptive mask, selector의 개별 latency와 end-to-end total은 분리 측정값이 없어 Not measured로 표시한다. SAM 실행 log에서 GPU는 NVIDIA GeForce RTX 5090으로 확인되지만, GPU 이름만으로 latency를 추정하지 않는다.

## 10. Limitations

1. **Annotation independence:** Carinthia-S mask는 SAM 2 기반 초기 mask를 expert가 검증·수정한 workflow를 사용했다. 다른 SAM-family method 평가는 일부 boundary prior를 공유할 수 있다. 이는 GT 오류 주장이 아니라 evaluation independence의 한계다.
2. **Label 6 reference:** Label 6은 conventional normal-production dataset이 아니다. Reference bank 선택의 외부 타당성은 별도로 평가해야 한다.
3. **Spatial/acquisition prior:** Pixelwise median/MAD model은 Carinthia-S의 strong spatial consistency와 single production layer에서 이점을 얻는다. Spatial misalignment, 다른 layer, SEM tool, imaging condition에 대한 robustness는 아직 평가되지 않았다.

## 11. 결과 출처와 재생성

- outputs_training_free_v2/report.json: fixed/global heatmap threshold
- outputs_heatmap_oracle_v1/report.json: per-image heatmap threshold oracle
- outputs_component_box_test_v1/report.json: tight component-box
- outputs_cpu_selector_v1/report.json: Final Selector, CI, class/size metrics
- outputs_cpu_selector_v1/selector_model.joblib: selector coefficients
- reports/carinthia_s_final_report.metrics.json: report-specific derived analysis

프로젝트 CPU environment에서 재생성:

~~~bash
.venv_cpu/bin/python -m training_free.build_final_report
~~~

현재 reports 디렉터리를 port 8000에서 제공하는 서버 주소:

<http://localhost:8000/carinthia_s_final_report.html>

## 12. References

1. C. Kofler and V. Hasić, “Carinthia-S dataset,” Zenodo, version v1, 2025. <https://doi.org/10.5281/zenodo.16895427>
2. V. Hasić, C. Kofler, and S. Krivić, “Towards Explaining SEM Defect Image Classification,” ECAI 2025, pp. 5463–5470, 2025. <https://doi.org/10.3233/FAIA251487>
3. A. Kirillov et al., “Segment Anything,” ICCV 2023, pp. 4015–4026. <https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html>
4. N. Ravi et al., “SAM 2: Segment Anything in Images and Videos,” arXiv:2408.00714, 2024. <https://arxiv.org/abs/2408.00714>
