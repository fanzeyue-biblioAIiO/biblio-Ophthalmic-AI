import os
import json
import time
from typing import Any, Dict, List

import pandas as pd
from openai import OpenAI

# =========================
# 1) Config
# =========================
INPUT_FILE = r""
INPUT_SHEET = "Include"

OUTPUT_DIR = r""
os.makedirs(OUTPUT_DIR, exist_ok=True)

RUN_TAG = "2501to3000" 
OUTPUT_XLSX = os.path.join(OUTPUT_DIR, f"oph_screen_results_{RUN_TAG}.xlsx")
OUTPUT_JSONL = os.path.join(OUTPUT_DIR, f"oph_screen_results_{RUN_TAG}.jsonl")

MODEL_NAME = "gpt-5-mini"

START_IDX = 2500  
END_IDX = 3000 
SAVE_EVERY = 20
MAX_RETRIES = 3
RETRY_SLEEP = 5

# =========================
# 2) Client
# =========================

API_KEY = ""

if not API_KEY:
    raise ValueError("OPENAI_API_KEY not found. Please set it in your environment variables.")

client = OpenAI(api_key=API_KEY)

# =========================
# 3) Prompt
# =========================
SCREENING_INSTRUCTIONS = r"""
You are an ophthalmic AI literature screening assistant. Your task is to classify a paper using the provided title and abstract, and return a structured JSON object for downstream tabulation.

Follow these rules strictly:

1. Use ONLY the provided title and abstract.
2. For single-choice fields, choose exactly one option.
3. Multi-select items have already been converted into separate judgment fields. For all judgment fields, output exactly one of:
   - "yes"
   - "no"
4. If the title/abstract does not provide enough information, output "unclear", but read carefully and think before assigning this answer.
5. If a field is conditionally not applicable, output "na".
6. Output ONLY one valid JSON object. Do not output markdown, code fences, comments, explanations, or any extra text.
7. Keep all fields in the output, even when the value is "na" or "unclear".
8. Classify input modality based on the data ACTUALLY provided to the model, not merely the original source data.
9. If images were converted into captions, reports, OCR text, or structured summaries, and the model only received the resulting text, classify the input as text-based, not image-based.
10. For this review, image modality includes ophthalmic images and image-like diagnostic maps or plots directly used as model input, such as visual field maps and corneal topography/tomography maps.
11. Study type priority:
   - If the paper develops, trains, fine-tunes, adapts, customizes, or re-trains a model, classify as "model_development_adaptation", even if it also includes validation.
   - If the paper does NOT develop/adapt the model, but evaluates an existing model as-is, classify as "existing_locked_model_evaluation".
   - If the paper mainly focuses on technical or methodological issues rather than model development/adaptation or evaluation of an existing locked model, classify as "technical_methodological_study".
   - Otherwise use "other" or "unclear" when necessary.
12. Study scope definitions:
   - "specific_disease" = clearly targeted disease or entity
   - "anatomical_disease_group" = disease group defined mainly by anatomy (e.g., retinal diseases, macular diseases, optic nerve diseases)
   - "multiple_general_ophthalmic_diseases" = multiple diseases, broad ophthalmic disease setting, or general ophthalmic disease classification
   - "non_disease_specific" = not centered on a disease entity, such as normal anatomy, image quality, segmentation, device studies, methodological studies
13. For disease-related cross-cutting subgroup fields:
   - "rare_disease" = yes only if the target disease/group is clearly rare/orphan/ultra-rare or strongly recognizable as a rare disease from the title/abstract
   - "pediatric_ophthalmic_diseases" = yes if the target population or disease focus is pediatric/children/neonatal/ROP/etc.
   - "bilateral_or_systemic_disease_associated_ophthalmic_diseases" = yes only when the study uses ophthalmic data to diagnose, screen, risk-stratify, or predict prognosis for a non-ophthalmic systemic condition. Do not mark yes merely because an ophthalmic disease is associated with a systemic disease.
   - "congenital_ophthalmic_diseases" = yes if congenital/present-at-birth disease focus is explicit
14. For model paradigm:
   - "conventional_machine_learning" includes regression, SVM, random forest, XGBoost, and similar non-deep models
   - "deep_learning" includes CNNs, deep neural networks, transformers, ViTs, LLMs, and related neural models when they are NOT explicitly described as foundation models
   - "foundation_model" only when the paper explicitly describes the model as a foundation model
   - "mixed" when multiple paradigm families are substantially used together
15. For base model access/source:
   - "develop_from_scratch_no_base_model_used" means no pre-existing model/checkpoint/weights/API model was used as the starting point
   - "based_on_model_with_accessible_weights" means the study used a model with accessible/open weights
   - "based_on_model_with_inaccessible_closed_weights" means the study used a closed/proprietary/API-only model without accessible weights
   - "academic_research_model" means a research/open academic-style base model
   - "commercial_model" means a proprietary/commercial vendor model
16. Field applicability:
   - "disease_specific_category" is only applicable when "study_scope" = "specific_disease"; otherwise output "na"
   - "development_*" fields are only applicable when "study_type" = "model_development_adaptation"; otherwise output "na"
   - "image_*" fields are only applicable when "input_image" = "yes"; otherwise output "na"
   - "foundation_model_type" is only applicable when "foundation_model_explicit" = "yes"; otherwise output "na"
17. Input modality structure definitions:
   - "single_input_unimodality" = one modality only, with a single input unit per case (e.g., CFP only, retinal OCT only, AS-OCT only, clinical note only)
   - "multi_view_multi_slice_longitudinal_single_modality" = still one modality only, but multiple views, slices, eyes, fields, or repeated acquisitions within that same modality are used as input (e.g., OD + OS CFP, disc-centered CFP + macula-centered CFP, multiple B-scans from one OCT volume)
   - "within_imaging_multimodality" = more than one imaging modality used together (e.g., CFP + OCT, OCT + OCTA)
   - "cross_domain_multimodality" = more than one input domain used together, such as image + text, image + structured clinical data, or text + structured clinical data
18. Note on longitudinal information:
   - "multi_view_multi_slice_longitudinal_single_modality" refers to the organizational structure of input within a single modality, not necessarily temporally ordered follow-up data
   - "time_series_longitudinal_data" refers specifically to temporally ordered input data actually used by the model
   - A study may satisfy both conditions
19. Foundation model rule:
   - Classify a study as a foundation model only if the paper explicitly describes the model as a "foundation model"
   - Do NOT infer foundation model status merely from terms such as transformer, ViT, GPT, LLM, multimodal model, or large model
20. Clinical task definitions:
   - "task_screening_referral_triage" = screening, referral decision, triage, referable disease identification, prioritization, or identification of cases needing further evaluation
   - "task_disease_diagnosis" = predicting or classifying disease presence/absence or diagnostic disease label
   - "task_lesion_or_biomarker_assessment" = lesion detection, localization, segmentation, quantification, or biomarker measurement
   - "task_subtype_classification_or_differential_diagnosis" = classification of disease subtype or differential diagnosis between alternative conditions
   - "task_severity_or_stage_grading" = disease severity grading or stage classification
   - "task_prognosis_or_progression_prediction" = future progression, prognosis, conversion risk, recurrence, or other future outcome prediction
   - "task_treatment_planning_or_treatment_response_prediction" = treatment need assessment, treatment selection, treatment planning, or treatment response prediction
   - "task_surgical_support" = intraoperative, perioperative, or surgical planning/support
   - "task_monitoring_or_follow_up_assessment" = follow-up assessment, monitoring, longitudinal reassessment, or tracking status over time when the main goal is not future prediction
21. Care setting or application context definitions:
   - "care_screening_and_population_health" = screening programs, community screening, public health, or population-level screening context
   - "care_routine_clinical_care" = routine clinic or hospital care
   - "care_ophthalmic_surgery" = ophthalmic surgical context
   - "care_teleophthalmology_or_remote_care" = teleophthalmology, remote care, remote screening, remote monitoring, or home/community capture for remote interpretation
   - "care_emergency_or_urgent_care" = emergency, urgent care, acute referral, or urgent evaluation setting
   - "care_longitudinal_follow_up_and_health_management" = longitudinal follow-up, chronic disease monitoring, ongoing health management
   - "care_patient_education_and_health_promotion" = patient education, counseling, awareness, self-management support, or health promotion

Return exactly this JSON structure with values restricted to the listed options:

{
  "study_scope": "specific_disease|anatomical_disease_group|multiple_general_ophthalmic_diseases|non_disease_specific",
  "disease_specific_category": "diabetic_retinal_diseases|macular_and_retinal_degeneration|glaucoma_and_optic_nerve_head_diseases|myopia_and_pathologic_myopia|cataract_and_lens_disorder|corneal_and_ocular_surface_diseases|retinal_vascular_diseases|vitreoretinal_interface_diseases_and_retinal_detachment|inherited_retinal_diseases|neuro_ophthalmic_diseases_and_non_glaucomatous_optic_neuropathies|uveitis_and_intraocular_inflammatory_diseases|ocular_tumor_and_oncology|other_specific_disease|na",

  "rare_disease": "yes|no",
  "pediatric_ophthalmic_diseases": "yes|no",
  "bilateral_or_systemic_disease_associated_ophthalmic_diseases": "yes|no",
  "congenital_ophthalmic_diseases": "yes|no",

  "study_type": "model_development_adaptation|existing_locked_model_evaluation|technical_methodological_study|other",

  "development_model_paradigm": "conventional_machine_learning|deep_learning|foundation_model|mixed|not_reported|na",

  "input_image": "yes|no",
  "input_text": "yes|no",
  "input_structured_tabular_clinical_data": "yes|no",
  "input_other": "yes|no",

  "image_color_fundus_photography_cfp": "yes|no|na",
  "image_retinal_oct": "yes|no|na",
  "image_anterior_segment_oct_as_oct": "yes|no|na",
  "image_widefield_or_ultra_widefield_fundus_imaging": "yes|no|na",
  "image_octa": "yes|no|na",
  "image_slit_lamp_photography": "yes|no|na",
  "image_visual_field_testing_perimetry_sap": "yes|no|na",
  "image_corneal_topography":"yes|no|na",
  "image_corneal_tomography": "yes|no|na",
  "image_fluorescein_angiography_fa_ffa": "yes|no|na",
  "image_indocyanine_green_angiography_icga": "yes|no|na",
  "image_fundus_autofluorescence_faf": "yes|no|na",
  "image_ultrasound_biomicroscopy_ubm": "yes|no|na",
  "image_b_scan_ocular_ultrasonography": "yes|no|na",
  "image_smartphone_based_ophthalmic_imaging": "yes|no|na",
  "image_other": "yes|no|na",

  "input_modality_structure": "single_input_unimodality|multi_view_multi_slice_longitudinal_single_modality|within_imaging_multimodality|cross_domain_multimodality",

  "foundation_model_explicit": "yes|no",
  "foundation_model_type": "vision_fm_unimodal|vision_fm_multimodal_imaging|vision_language_fm|language_fm_llm_text_only|general_clinical_multimodal_fm|na",

  "time_series_longitudinal_data": "yes|no",

  "task_screening_referral_triage": "yes|no",
  "task_disease_diagnosis": "yes|no",
  "task_lesion_or_biomarker_assessment": "yes|no",
  "task_subtype_classification_or_differential_diagnosis": "yes|no",
  "task_severity_or_stage_grading": "yes|no",
  "task_prognosis_or_progression_prediction": "yes|no",
  "task_treatment_planning_or_treatment_response_prediction": "yes|no",
  "task_surgical_support": "yes|no",
  "task_monitoring_or_follow_up_assessment": "yes|no",

  "care_screening_and_population_health": "yes|no",
  "care_routine_clinical_care": "yes|no",
  "care_ophthalmic_surgery": "yes|no",
  "care_teleophthalmology_or_remote_care": "yes|no",
  "care_emergency_or_urgent_care": "yes|no",
  "care_longitudinal_follow_up_and_health_management": "yes|no",
  "care_patient_education_and_health_promotion": "yes|no"
}
"""

schema_properties = {
    "study_scope": {
        "type": "string",
        "enum": [
            "specific_disease",
            "anatomical_disease_group",
            "multiple_general_ophthalmic_diseases",
            "non_disease_specific",
        ],
    },
    "disease_specific_category": {
        "type": "string",
        "enum": [
            "diabetic_retinal_diseases",
            "macular_and_retinal_degeneration",
            "glaucoma_and_optic_nerve_head_diseases",
            "myopia_and_pathologic_myopia",
            "cataract_and_lens_disorder",
            "corneal_and_ocular_surface_diseases",
            "retinal_vascular_diseases",
            "vitreoretinal_interface_diseases_and_retinal_detachment",
            "inherited_retinal_diseases",
            "neuro_ophthalmic_diseases_and_non_glaucomatous_optic_neuropathies",
            "uveitis_and_intraocular_inflammatory_diseases",
            "ocular_tumor_and_oncology",
            "other_specific_disease",
            "na",
        ],
    },

    "rare_disease": {"type": "string", "enum": ["yes", "no"]},
    "pediatric_ophthalmic_diseases": {"type": "string", "enum": ["yes", "no"]},
    "bilateral_or_systemic_disease_associated_ophthalmic_diseases": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "congenital_ophthalmic_diseases": {"type": "string", "enum": ["yes", "no"]},

    "study_type": {
        "type": "string",
        "enum": [
            "model_development_adaptation",
            "existing_locked_model_evaluation",
            "technical_methodological_study",
            "other",
        ],
    },

    "development_model_paradigm": {
        "type": "string",
        "enum": [
            "conventional_machine_learning",
            "deep_learning",
            "foundation_model",
            "mixed",
            "not_reported",
            "na",
        ],
    },

    "input_image": {"type": "string", "enum": ["yes", "no"]},
    "input_text": {"type": "string", "enum": ["yes", "no"]},
    "input_structured_tabular_clinical_data": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "input_other": {"type": "string", "enum": ["yes", "no"]},

    "image_color_fundus_photography_cfp": {
        "type": "string",
        "enum": ["yes", "no", "na"],
    },
    "image_retinal_oct": {
        "type": "string",
        "enum": ["yes", "no", "na"],
    },
    "image_anterior_segment_oct_as_oct": {
        "type": "string",
        "enum": ["yes", "no", "na"],
    },
    "image_widefield_or_ultra_widefield_fundus_imaging": {
        "type": "string",
        "enum": ["yes", "no", "na"],
    },
    "image_octa": {
        "type": "string",
        "enum": ["yes", "no", "na"],
    },
    "image_slit_lamp_photography": {
        "type": "string",
        "enum": ["yes", "no", "na"],
    },
    "image_visual_field_testing_perimetry_sap": {
        "type": "string",
        "enum": ["yes", "no", "na"],
    },
    "image_corneal_topography": {
        "type": "string",
        "enum": ["yes", "no", "na"],
    },
    "image_corneal_tomography": {
        "type": "string",
        "enum": ["yes", "no", "na"],
    },
    "image_fluorescein_angiography_fa_ffa": {
        "type": "string",
        "enum": ["yes", "no", "na"],
    },
    "image_indocyanine_green_angiography_icga": {
        "type": "string",
        "enum": ["yes", "no", "na"],
    },
    "image_fundus_autofluorescence_faf": {
        "type": "string",
        "enum": ["yes", "no", "na"],
    },
    "image_ultrasound_biomicroscopy_ubm": {
        "type": "string",
        "enum": ["yes", "no", "na"],
    },
    "image_b_scan_ocular_ultrasonography": {
        "type": "string",
        "enum": ["yes", "no", "na"],
    },
    "image_smartphone_based_ophthalmic_imaging": {
        "type": "string",
        "enum": ["yes", "no", "na"],
    },
    "image_other": {
        "type": "string",
        "enum": ["yes", "no", "na"],
    },

    "input_modality_structure": {
        "type": "string",
        "enum": [
            "single_input_unimodality",
            "multi_view_multi_slice_longitudinal_single_modality",
            "within_imaging_multimodality",
            "cross_domain_multimodality",
        ],
    },

    "foundation_model_explicit": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "foundation_model_type": {
        "type": "string",
        "enum": [
            "vision_fm_unimodal",
            "vision_fm_multimodal_imaging",
            "vision_language_fm",
            "language_fm_llm_text_only",
            "general_clinical_multimodal_fm",
            "na",
        ],
    },

    "time_series_longitudinal_data": {
        "type": "string",
        "enum": ["yes", "no"],
    },

    "task_screening_referral_triage": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "task_disease_diagnosis": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "task_lesion_or_biomarker_assessment": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "task_subtype_classification_or_differential_diagnosis": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "task_severity_or_stage_grading": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "task_prognosis_or_progression_prediction": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "task_treatment_planning_or_treatment_response_prediction": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "task_surgical_support": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "task_monitoring_or_follow_up_assessment": {
        "type": "string",
        "enum": ["yes", "no"],
    },

    "care_screening_and_population_health": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "care_routine_clinical_care": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "care_ophthalmic_surgery": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "care_teleophthalmology_or_remote_care": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "care_emergency_or_urgent_care": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "care_longitudinal_follow_up_and_health_management": {
        "type": "string",
        "enum": ["yes", "no"],
    },
    "care_patient_education_and_health_promotion": {
        "type": "string",
        "enum": ["yes", "no"],
    },
}

JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": schema_properties,
    "required": list(schema_properties.keys()),
}

def build_input_text(title: str, abstract: str) -> str:
    title = "" if pd.isna(title) else str(title).strip()
    abstract = "" if pd.isna(abstract) else str(abstract).strip()
    return f"Please classify the following paper using the required JSON format.\n\nTitle: {title}\nAbstract: {abstract}"

def classify_one(title: str, abstract: str) -> Dict[str, Any]:
    input_text = build_input_text(title, abstract)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.responses.create(
                model=MODEL_NAME,
                instructions=SCREENING_INSTRUCTIONS,
                input=input_text,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "ophthalmic_ai_screening",
                        "schema": JSON_SCHEMA,
                        "strict": True,
                    }
                },
            )
            return json.loads(response.output_text)
        except Exception as e:
            print(f"[Retry {attempt}/{MAX_RETRIES}] API error: {e}")
            if attempt == MAX_RETRIES:
                raise
            time.sleep(RETRY_SLEEP)

def save_jsonl(records: List[Dict[str, Any]], filepath: str) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def save_progress(records: List[Dict[str, Any]]) -> None:
    out_df = pd.DataFrame(records)
    out_df.to_excel(OUTPUT_XLSX, index=False)
    save_jsonl(records, OUTPUT_JSONL)
    print(f"[Auto-saved] {len(records)} records -> {OUTPUT_XLSX}")

def main():
    df = pd.read_excel(INPUT_FILE, sheet_name=INPUT_SHEET)

    required_cols = ["Title", "Abstract"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in sheet '{INPUT_SHEET}': {missing}")

    df_test = df.iloc[START_IDX:END_IDX].copy().reset_index(drop=True)

    print(f"Total papers in file sheet '{INPUT_SHEET}': {len(df)}")
    print(f"Processing papers {START_IDX + 1} to {START_IDX + len(df_test)} ...")
    print(f"Auto-save every {SAVE_EVERY} papers")
    print(f"Output dir: {OUTPUT_DIR}")

    results = []

    for i, row in df_test.iterrows():
        global_idx = START_IDX + i + 1
        print(f"\nProcessing paper {global_idx} ({i + 1}/{len(df_test)})")

        title = row["Title"]
        abstract = row["Abstract"]

        try:
            result = classify_one(title, abstract)

            print(f"study_scope: {result.get('study_scope', 'MISSING')}")

            merged = row.to_dict()
            merged["source_sheet"] = INPUT_SHEET
            merged["source_row_number"] = global_idx

            for k, v in result.items():
                merged[k] = v

            merged["api_status"] = "success"
            merged["api_error"] = ""

        except Exception as e:
            print("study_scope: API_FAILED")

            merged = row.to_dict()
            merged["source_sheet"] = INPUT_SHEET
            merged["source_row_number"] = global_idx
            merged["api_status"] = "failed"
            merged["api_error"] = str(e)

        results.append(merged)

        if (i + 1) % SAVE_EVERY == 0:
            save_progress(results)

    # 最后一批不足 SAVE_EVERY 的也保存
    save_progress(results)

    print("\nDone.")
    print(f"Saved Excel: {OUTPUT_XLSX}")
    print(f"Saved JSONL: {OUTPUT_JSONL}")

if __name__ == "__main__":
    main()