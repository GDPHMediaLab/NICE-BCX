# Neoadjuvant Immuno-ChEmotherapy predictor based on Body Composition eXtension (NICE-BCX)



## Clinical Demand
Existing predictive models for NSCLC largely rely on tumor-intrinsic characteristics. Yet, treatment response is fundamentally a dynamic cross-scale interplay between the microscopic tumor ecosystem and macroscopic host systemic factors. Beyond a passive consequence of malnutrition, unfavorable shifts in host body composition, notably the depletion of skeletal muscle and adipose tissue, are the macroscopic signs of local ecological dysregulation, a tumor-induced disruption of systemic homeostasis. In this context, the tumor actively orchestrates systemic metabolic instability and inflammatory stress, which collectively compromise host immune function and blunt therapeutic efficacy. While conventional, non-specific metrics like body mass index (BMI) yield conflicting prognostic data by confounding lean mass depletion with generalized adiposity. By contrast, routine CT-based volumetric analysis enables high-precision quantification of tissue compartments and host metabolic status.

## Novelty
Prior studies on body composition-based prediction are limited by manual 2D segmentation, incomplete anatomical assessment and single-center cohorts. Moreover, existing frameworks rarely integrate longitudinal body composition trajectories with dynamic tumor responses, hindering their clinical application for MPR prediction. To bridge these technological and knowledge gaps, we conducted a six-center retrospective study leveraging a fully automated, deep learning-driven pipeline to simultaneously extract 3D body composition and tumor features from routine chest CT scans. By evaluating both baseline multidimensional metrics and their spatiotemporal evolution during NCIT, we hypothesized that integrating AI-derived host body composition dynamics with tumor signatures would synergistically enhance predictions of MPR and disease-free survival (DFS). Ultimately, this cross-scale tumor-host strategy offers a non-invasive, holistic tool to advance precision oncology and guide host-directed interventions for resectable NSCLC.


This repository is for the research study *"NICE-BCX: An AI Agent for dynamic body composition and tumor profiling to predict neoadjuvant chemoimmunotherapy response and survival in NSCLC".* The research article is currently under submission.

### Key Features

We summarize the key contributions of this work in three parts: 1) volumetric body composition segmentation, 2) body composition quantification, and 3) treatment response prediction model.

✔ **Volumetric body composition segmentation**
- We used our previously developed deep learning model (AutoPanoM v1.0.0.0, MediaLab) to automatically locate vertebrae and pre-segment five body composition components, including vertebrae, skeletal muscle (SM), subcutaneous adipose tissue (SAT), visceral adipose tissue (VAT), and intermuscular fat tissue (IMAT). This model was developed using the nnUNet framework with three-dimensional (3D) full-resolution adaptive segmentation, trained on a cohort of more than 3000 CT cases.

✔ **Body composition quantification**
- We quantified the volume of each tissue component from the first slice of first thoracic vertebra through the last slice of twelfth thoracic vertebra, as determined by the automated model. To adjust for individual body size, these volumes were indexed to height squared (cm³/m²), producing four volumetric metrics: skeletal muscle volume index (SMVI), intermuscular adipose volume index (IMVI), subcutaneous adipose volume index (SAVI), and visceral adipose volume index (VAVI).

✔ **NICE-BCX Agent**
- To facilitate direct clinical implementation, we developed the NICE-BCX as an interactive decision-support agent. The system is designed to enable the accurate and efficient quantification of body composition in clinical settings through an automated, AI-driven pipeline. By responding to natural language queries, the agent autonomously performs three-dimensional image segmentations, extracts multidimensional features, provides clinical interpretation, and generates a standardized analysis report. This comprehensive workflow not only facilitates the precise estimation of MPR probability and 1-year DFS risk but also potentially integrates into multidisciplinary team consultations to guide personalized treatment strategies.

## Environment Setup

NICE-BCX uses Python 3.11 and [uv](https://docs.astral.sh/uv/). Install one PyTorch variant; the CPU and GPU variants are mutually exclusive.

### CPU

```bash
uv sync --extra cpu
```

### NVIDIA GPU (CUDA 12.8)

Install this variant only on a machine with a compatible NVIDIA driver:

```bash
uv sync --extra gpu
```

The tumor-radiomics skill uses CUDA automatically when it is available, otherwise it falls back to CPU. Set `NICE_BCX_DEVICE=cpu` or `NICE_BCX_DEVICE=cuda` to override automatic selection; the latter fails fast when CUDA is unavailable.


<!-- # Usage Guide

This repository provides a complete workflow for body composition analysis and treatment response prediction. Follow the guides below based on your needs:

## 🔧 For Data Preprocessing: Preparing CT Images

If you need to preprocess raw DICOM CT scans for body composition analysis:

👉 **See [preprocessing/README.md](preprocessing/README.md)** for detailed instructions on:
- DICOM to NIfTI conversion
- Image resampling and spatial standardization
- HU windowing
- Intensity normalization
- Body composition segmentation using nnU-Net

The preprocessing pipeline (`preprocessing/pipeline.ipynb`) provides a complete workflow to transform raw DICOM files into normalized, segmented images ready for analysis.

## 📱 For End Users: Using the NICE-BC Application

If you want to use the NICE-BC software for body composition analysis and treatment response prediction:

👉 **See [app/README.md](app/README.md)** for detailed instructions on:
- Installation methods (source code or binary release)
- Demo data download
- Output management
- Model access information

## 🔬 For Researchers: Training Custom Models

If you want to train your own body composition segmentation models using nnU-Net:

👉 **See [seg_tools/README.md](seg_tools/README.md)** for detailed instructions on:
- Dataset preparation and structure
- Model architecture configurations
- Training commands for spine localization and body composition segmentation
- Inference commands with different step sizes -->


## Workflow Overview

```
Natural-language clinical request + patient metadata + paired CT data
                              |
                              v
                 NICE-BCX Agent: interprets request,
                    validates inputs, and plans tasks
                              |
              +---------------+----------------+
              |                                |
              v                                v
 Body-composition branch               Tumor branch
 T1-T12 quantification                 Pre/post radiomics MPR score
 (CT + BC + SpineSeg)                  (CT + tumor mask)
              |                                |
              +---------------+----------------+
                              |
                              v
                   Agent combines available evidence
                              |
              +---------------+----------------+
              |                                |
              v                                v
       CSM MPR and DFS prediction       Body-composition Type I-VI
              |                                |
              +---------------+----------------+
                              |
                              v
          Traceable clinical interpretation and standardized report
```

## Demo: Conversational Efficacy Assessment

The NICE-BCX agent responds to natural-language clinical queries — no scripts to run, no parameters to tune. Just describe the patient and what you need, and the agent orchestrates the full pipeline autonomously.

The bundled example data contain paired pre- and post-treatment scans for patient 59527. This is a female patient aged 58 years, 159 cm tall, a never smoker, with PD-L1-negative disease and other pathologic type.

---

> 👤 **User**
>
> I've got a lung cancer patient, 59527 — female, 58 years old, 159 cm, never smoker, PD-L1 negative, pathologic type other. This patient went through neoadjuvant therapy and we have pre- and post-treatment CT scans.
>
> Run the full efficacy assessment pipeline for me: body composition metrics (SMVI, VAVI, SAVI) over T1–T12, the tumor radiomics MPR score, the CSM MPR probability and DFS risk, and the body composition Type I–VI classification. Walk me through each step.

> 🤖 **NICE-BCX Agent**
>
> Got it — I'll run the full pipeline for 59527 in order. Steps 1 and 2 are independent, so I'll parallelize them; Steps 3 and 4 build on those outputs. Here's what I found.
>
> **Step 1 · Body composition (T1-T12):**
>
> | Metric | Pre-treatment | Post-treatment | Change |
> |---|---:|---:|---:|
> | SMVI (cm3/m2) | 1075.91 | 1376.56 | +27.94% |
> | VAVI (cm3/m2) | 123.78 | 107.99 | -12.76% |
> | SAVI (cm3/m2) | 772.09 | 1071.26 | +38.75% |
>
> **Step 2 · Tumor radiomics MPR score** — `0.3393` from the paired pre/post early-fusion model.
>
> **Step 3 · CSM MPR / DFS prediction:**
>
> | | Result |
> |---|---|
> | **MPR probability** | **64.33%** |
> | **DFS risk score** | **-1.6641 -> Low risk** |
>
> **Step 4 · Body composition typing** — SMVI -> Type VI · VAVI -> Type I · SAVI -> Type III.
>
> **Bottom line:** The CSM model estimated a 64.33% MPR probability with low DFS risk. The body-composition response was increased muscle (Type VI), decreased visceral fat (Type I), and increased subcutaneous fat (Type III).

---

## Important Note: NICE-BCX Agent System

The repository includes Claude skills for body-composition quantification, tumor radiomics MPR scoring, CSM MPR/DFS prediction, and body-composition Type classification. They are available under [`.claude/skills`](.claude/skills) and can operate on prepared inputs such as the bundled example data.

⚠️ **The segmentation-related tools and models used to generate the required body-composition, spine, and tumor masks are not currently distributed.** To access these toolkits, please contact:

📧 **Prof. Zhenwei Shi**: [shizhenwei@gdph.org.cn](mailto:shizhenwei@gdph.org.cn)

In your request, please include:
- Your name and institutional affiliation
- Intended research purpose
- Brief description of your project

Access to the unavailable segmentation toolkits is provided for research purposes only and requires approval from the development team.

## Main Developers

 - [Prof. Zhenwei Shi](https://github.com/zhenweishi) <sup/>1, 2
 - MD. Yilong Huang <sup/>3
 - [MSc. Zhitao Wei](https://github.com/kissablemt) <sup/>1, 2
 - MD. Changhong Liang <sup/>1, 2
 - MD. Zaiyi Liu <sup/>1, 2

<sup>1</sup> Department of Radiology, Guangdong Provincial People's Hospital (Guangdong Academy of Medical Sciences), Southern Medical University, China <br/>
<sup>2</sup> Guangdong Provincial Key Laboratory of Artificial Intelligence in Medical Image Analysis and Application, China <br/>
<sup>3</sup> Department of Medical Imaging, the First Affiliated Hospital of Kunming Medical University, Kunming, Yunnan, China <br/>

## Contact

📧 For collaboration inquiries, please contact Prof. Zhenwei Shi at [shizhenwei@gdph.org.cn](mailto:shizhenwei@gdph.org.cn).
