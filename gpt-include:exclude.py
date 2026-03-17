import os
import re
import time
import pandas as pd
from openai import OpenAI

API_KEY = ""

INPUT_FILE = ""
OUTPUT_DIR = ""
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "")


def call_qwen(prompt):
    client = OpenAI(
        api_key=API_KEY
    )

    try:
        response = client.chat.completions.create(
            model="gpt-5-mini",
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"ERROR: {e}"


def parse_binary_response(text):
    """
    解析如下格式：
    1;0;0;0;0

    对应：
    Inclusion;Excl_1;Excl_2;Excl_3;Excl_4
    """
    result = {
        "Inclusion": None,
        "Excl_1": None,
        "Excl_2": None,
        "Excl_3": None,
        "Excl_4": None,
    }

    if not isinstance(text, str) or not text.strip():
        return result

    text = text.strip()

    m = re.search(
        r"\b([01])\s*;\s*([01])\s*;\s*([01])\s*;\s*([01])\s*;\s*([01])\b",
        text
    )
    if not m:
        return result

    result["Inclusion"] = int(m.group(1))
    result["Excl_1"] = int(m.group(2))
    result["Excl_2"] = int(m.group(3))
    result["Excl_3"] = int(m.group(4))
    result["Excl_4"] = int(m.group(5))

    return result


def decide_final_classification(inclusion, excl1, excl2, excl3, excl4):
    """
    规则：
    10000 -> INCLUDE
    后四位任意一个为1 -> EXCLUDE
    其他 -> REVIEW
    """
    values = [inclusion, excl1, excl2, excl3, excl4]

    if any(v is None for v in values):
        return "PARSE_ERROR"

    if [inclusion, excl1, excl2, excl3, excl4] == [1, 0, 0, 0, 0]:
        return "INCLUDE"

    if any(v == 1 for v in [excl1, excl2, excl3, excl4]):
        return "EXCLUDE"

    return "REVIEW"


def build_prompt(title, abstract, n):
    if pd.isna(title):
        title = ""

    if pd.isna(abstract):
        abstract = ""

    return f"""

You are screening ophthalmology medical AI literature.

Evaluate the following record according to the criteria below.

Judge the paper based on its overall semantic context, not just specific terms.

--------------------------------

INCLUSION CRITERIA: AI in opthalmology studies

--------------------------------

EXCLUSION CRITERIA

1. Not article/original investigation publication type; Exclude systematic review and meta-analysis 

2. Animal studies

3. Not AI research
Exclude studies that mention AI as a future direction

4. Not relevant to ophthalmology
Exclude studies that are relevant to many medical specialties or general medicine and ophthalmology is only one of the examples
Examples (only titles are listed):
-Curriculum-Based Augmented Fourier Domain Adaptation for Robust Medical Image Segmentation
-Improving Representation of High-frequency Components for Medical Visual Foundation Models
-Do I know this? Segmentation uncertainty under domain shift
-2D Reconfigurable Memory Device Enabled by Defect Engineering for Multifunctional Neuromorphic Computing
-Coarse-to-fine visual representation learning for medical images via class activation maps
-Med-VCD: Mitigating hallucination for medical large vision language models through visual contrastive decoding
-Code-free deep learning for multi-modality medical image classification

Examples of tricky cases:
Case 1: 
Title: Knowledge and attitude of medical students towards artificial intelligence in ophthalmology in Riyadh, Saudi Arabia: a cross-sectional study
Exclude reason: Exclude studies about AI for educational or non-clinical tasks except patient education (e.g. AI for paper writing, AI for medical student education or trainee education)

Case 2:
Title: Prognostic value of clinical and radiomic parameters in patients with liver metastases from uveal melanoma
Exclude reason: Exclude studies that input data for AI models were primarily based on non-ophthalmic imaging (e.g., abdominal CT/MRI for metastasis assessment) or systemic laboratory parameters, rather than ophthalmic imaging or ocular-specific clinical parameters, to study topics like liver metastasis of ocular tumor

Case 3:
Title: Non-invasive biopsy diagnosis of diabetic kidney disease via deep learning applied to retinal images: a population-based study
Include reason: Unlike Case 2, the present study utilized ocular imaging for detecting systemic conditions.

Case 4: Health Economic and Safety Considerations for Artificial Intelligence Applications in Diabetic Retinopathy Screening
Exclude reason: Exclude studies about the social or economic impact of AI

Case 5: Impact of polymer source variations on hydrogel structure and product performance in dexamethasone-loaded ophthalmic inserts
Exclude reason: Exclude studies about AI in biomedical research (e.g. AI for protein structure prediction, machine learning for bioinformatics research)

Case 6: OIMHS: An Optical Coherence Tomography Image Dataset Based on Macular Hole Manual Segmentation
Exclude reason: Exclude studies that present a dataset for benchmark and state the potential that the dataset can be used to evaluate AI, but do not do an evaluation
--------------------------------

IMPORTANT DECISION RULE

For the inclusion criterion and for each of the four exclusion categories, output whether the record meets that criterion using only 0 or 1.

Use:
1 = yes, the record meets that criterion
0 = no, the record does not meet that criterion

You must output five numbers separated by ";"
in the form of at the beginning of your response
Inclusion;Excl_1;Excl_2;Excl_3;Excl_4
example: 1;0;0;0;0 or 0;1;0;0;0

Interpretation:
- Inclusion = 1 means the record meets the inclusion criterion.
- Excl_1 = 1 means the record meets exclusion category 1.
- Excl_2 = 1 means the record meets exclusion category 2.
- Excl_3 = 1 means the record meets exclusion category 3.
- Excl_4 = 1 means the record meets exclusion category 4.

Please also provide your reasons. 

--------------------------------

Record {n}

Title:
{title}

Abstract:
{abstract}

"""


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_excel(INPUT_FILE)

    if "Title" not in df.columns or "Abstract" not in df.columns:
        print("Excel must contain Title and Abstract columns")
        return

    df["Inclusion"] = ""
    df["Excl_1"] = ""
    df["Excl_2"] = ""
    df["Excl_3"] = ""
    df["Excl_4"] = ""
    df["Classification"] = ""
    df["API_Response"] = ""

    total = len(df)
    print(f"Total records: {total}")

    for i, row in df.iloc[0:].iterrows():
        n = i + 1
        print(f"Processing {n}/{total}")

        prompt = build_prompt(row["Title"], row["Abstract"], n)
        response = call_qwen(prompt)
        parsed = parse_binary_response(response)

        inclusion = parsed["Inclusion"]
        excl1 = parsed["Excl_1"]
        excl2 = parsed["Excl_2"]
        excl3 = parsed["Excl_3"]
        excl4 = parsed["Excl_4"]

        final_classification = decide_final_classification(
            inclusion, excl1, excl2, excl3, excl4
        )

        df.at[i, "Inclusion"] = inclusion
        df.at[i, "Excl_1"] = excl1
        df.at[i, "Excl_2"] = excl2
        df.at[i, "Excl_3"] = excl3
        df.at[i, "Excl_4"] = excl4
        df.at[i, "Classification"] = final_classification
        df.at[i, "API_Response"] = response

        print(
            f"Inclusion={inclusion}, Excl_1={excl1}, Excl_2={excl2}, "
            f"Excl_3={excl3}, Excl_4={excl4} -> {final_classification}"
        )

        if n % 20 == 0:
            temp_file = os.path.join(OUTPUT_DIR, "")
            df.to_excel(temp_file, index=False)
            print("Temporary saved")

        time.sleep(0.5)

    df.to_excel(OUTPUT_FILE, index=False)
    print("Finished")
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()