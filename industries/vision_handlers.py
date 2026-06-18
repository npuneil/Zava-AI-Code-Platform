"""Vision tab handlers for the AI Tour Houston demo.

One entry per `(industry, vision_tab_id)`:
- `vision_kind`: "describe" → call `vision_client.describe_image` with `context`
                 "classify" → call `vision_client.classify_image`
- `module`: key into `ov_engine.MOCK_RESPONSES` (so the mock fallback is
            industry-specific)
- `prompt_template(vision)` -> the user prompt fed to the SLM after the
                                vision step
- `system`: SLM system prompt

The healthcare vision tab also exposes a follow-up chat (`*_chat_system`),
used by the dedicated chat route in app.py.

Lifted from CDW-Vision-Showcase-v2 — prompts are demo-tuned, kept verbatim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class VisionTabConfig:
    vision_kind: str           # "describe" | "classify"
    vision_context: str        # passed to vision_client.describe_image
    module: str                # key into ov_engine.MOCK_RESPONSES
    system: str
    prompt_template: Callable  # (vision: VisionResult) -> str


def _oilgas_prompt(vision) -> str:
    return (
        f"An upstream / midstream oil & gas asset (pipeline, wellhead, separator, flange, or pressure "
        f"vessel) was photographed by a field technician. The on-device vision AI described the image as:\n\n"
        f"\"{vision.description}\"\n\n"
        f"Generate a structured asset integrity inspection report. Include: asset classification, "
        f"a findings table (finding, API/ASME code reference, status, severity), corrosion / leak / "
        f"mechanical damage assessment, risk rating, immediate actions with timelines, and chain of "
        f"custody. Reference relevant codes (API 570 piping, API 510 vessels, API 653 tanks, ASME B31.4 "
        f"liquid pipelines, ASME B31.8 gas pipelines, NACE corrosion). End with a note on why running "
        f"this offline on the Intel NPU matters in remote Permian / Eagle Ford / Gulf Coast field "
        f"locations where bandwidth is limited and proprietary asset data should never touch the cloud."
    )


def _healthcare_prompt(vision) -> str:
    return (
        f"A medical image was captured on a clinician's device and the on-device vision AI described it as:\n\n"
        f"\"{vision.description}\"\n\n"
        f"Based on this visual description, generate a structured radiology-style assessment. "
        f"Include: imaging modality and region, key findings table (finding, location, significance), "
        f"clinical impression, recommended follow-up, and urgency level. "
        f"Keep tables to 3-4 columns — simple and scannable for a busy clinician. "
        f"End with a HIPAA compliance note about on-device processing."
    )


def _construction_prompt(vision) -> str:
    return (
        f"A construction jobsite photograph was captured by a superintendent or safety inspector. "
        f"The on-device vision AI classified it as:\n\n"
        f"Category: {vision.category or 'Structural Damage'}\n"
        f"Severity: {vision.severity or 'High'}\n"
        f"Confidence: {vision.confidence or 87}%\n"
        f"Description: \"{vision.description}\"\n\n"
        f"Generate a detailed jobsite hazard and code inspection report. Include: hazard classification, "
        f"findings table (finding, code reference, status, severity), OSHA exposure assessment, risk "
        f"rating, required corrective actions with timelines, recommended next steps, and chain of "
        f"custody. Reference relevant codes (IBC, ACI 318 concrete, AISC steel, NEC electrical, OSHA "
        f"1926 construction). Emphasize that this report was generated offline on-device — usable on "
        f"any Houston-area jobsite, including those with poor cellular coverage."
    )


VISION_HANDLERS: dict[tuple[str, str], VisionTabConfig] = {
    ("energy", "asset_inspection"): VisionTabConfig(
        vision_kind="describe",
        vision_context="oilgas",
        module="asset_inspection",
        system=(
            "You are an oil & gas asset integrity AI running on-device via Intel NPU for upstream and "
            "midstream field inspections. Generate professional integrity reports with API / ASME / NACE "
            "code references. Use markdown tables and clear formatting. Emphasize offline / on-device "
            "capability for remote field sites and the protection of proprietary asset data."
        ),
        prompt_template=_oilgas_prompt,
    ),
    ("healthcare", "clinical_vision"): VisionTabConfig(
        vision_kind="describe",
        vision_context="healthcare",
        module="clinical_vision",
        system=(
            "You are a clinical AI assistant running on-device for HIPAA compliance. "
            "Generate structured imaging assessments from image descriptions. "
            "Use clear markdown with simple tables. This is for clinical decision support only — "
            "not a diagnostic replacement. Emphasize that no PHI left the device."
        ),
        prompt_template=_healthcare_prompt,
    ),
    ("construction", "jobsite_hazard"): VisionTabConfig(
        vision_kind="classify",
        vision_context="construction",
        module="jobsite_hazard",
        system=(
            "You are a construction jobsite inspection AI running on-device for offline field use by "
            "superintendents, safety officers, and quality inspectors. Generate professional reports "
            "with code references (IBC, ACI 318, AISC, NEC, OSHA 1926). Use markdown tables and clear "
            "formatting. Emphasize offline / on-device capability and the value of generating reports "
            "right at the jobsite rather than hours later from the trailer."
        ),
        prompt_template=_construction_prompt,
    ),
}


# Healthcare follow-up chat (single config, no tab tuple needed)
HEALTHCARE_CHAT_SYSTEM = (
    "You are a clinical AI assistant running on-device via Intel NPU. "
    "You help clinicians interpret imaging assessments, prepare patient communications, "
    "and make clinical decisions. All processing is HIPAA-compliant — no data leaves the device. "
    "Be concise and clinically practical."
)


def healthcare_chat_prompt(question: str, context: str) -> str:
    return (
        f"The clinician previously received this on-device AI imaging assessment:\n\n"
        f"---\n{context[:2000]}\n---\n\n"
        f"The clinician now asks: \"{question}\"\n\n"
        f"Provide a clear, concise, clinically useful answer. Use markdown formatting. "
        f"If the question is about patient communication, use plain language suitable for patients. "
        f"Keep your response focused and under 200 words."
    )


# Per-industry sample images (relative to /static/demo_images/<industry>/)
SAMPLE_IMAGES: dict[str, list[dict]] = {
    "energy": [
        {"name": "Pipeline asset (corroded flange)", "file": "pipeline_asset.png"},
    ],
    "healthcare": [
        {"name": "Brain MRI sheet", "file": "clinical_scan.png"},
    ],
    "construction": [
        {"name": "Roof / structural damage", "file": "roof_damage.png"},
    ],
}
