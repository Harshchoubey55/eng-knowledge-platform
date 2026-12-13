"""Generate the PDF, DOCX and TXT parts of the evaluation corpus deterministically.

The Markdown documents in data/corpus are hand-written. This script renders the
versioned design guides as PDF and DOCX (so the parsers are exercised on real
binary formats with pages, running headers, heading styles and tables) and the
release notes as plain text. Output is committed; rerun after editing the specs.

    python scripts/build_corpus.py
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "corpus"
FIXED_DATE = dt.datetime(2026, 11, 1, tzinfo=dt.UTC)

THERMAL = {
    "1.0": {
        "throttle": 95, "isp": 105, "shutdown": 115, "skin": 45,
        "fan": "Aurora A7 reference designs are passively cooled; no fan control is defined.",
        "extra": None,
    },
    "2.0": {
        "throttle": 92, "isp": 100, "shutdown": 110, "skin": 43,
        "fan": "Aurora X2 automotive designs may use a fan; fan control starts at 70 C board temperature.",
        "extra": ("Change summary",
                  "Version 2.0 lowers the CPU/GPU throttling threshold from 95 C to 92 C, the camera ISP threshold "
                  "from 105 C to 100 C, and the emergency shutdown threshold from 115 C to 110 C, after field "
                  "returns showed solder fatigue on units that repeatedly reached 112 C. Skin limit lowered to 43 C."),
    },
}


def thermal_sections(v: str) -> list[tuple[str, list[str]]]:
    p = THERMAL[v]
    secs = [
        ("1 Scope", [
            "This guide defines the thermal limits and governor behaviour for Aurora platform reference designs. "
            "It applies to Aurora A7, Aurora A5 and Aurora X2 boards running thermal_mgr.",
            "Board vendors must validate their enclosure against these limits before certification.",
        ]),
        ("2 Thermal limits", [
            f"The thermal governor starts throttling CPU and GPU clocks at {p['throttle']} C junction temperature. "
            f"The camera ISP clock is throttled at {p['isp']} C.",
            f"An emergency shutdown with THERM_TRIP is triggered at {p['shutdown']} C junction temperature. "
            f"The skin temperature limit is {p['skin']} C.",
        ]),
        ("3 Sensor placement", [
            "Each SoC exposes 12 TSENS sensors. The governor uses the maximum of the CPU cluster sensors for CPU "
            "decisions and the GPU sensor for GPU decisions.",
            "Sensor calibration fuses are read at boot. If they are missing, TSENS_CAL_INVALID is logged and the "
            "governor applies limits 5 C lower than nominal.",
        ]),
        ("4 Cooling", [p["fan"]]),
        ("5 Validation", [
            "Run the 30 minute sustained GPU workload at 35 C ambient. The device must not reach the shutdown "
            "threshold and must not exceed the skin limit for more than 60 seconds.",
        ]),
    ]
    if p["extra"]:
        secs.append(("6 " + p["extra"][0], [p["extra"][1]]))
    return secs


def build_pdfs() -> None:
    from fpdf import FPDF

    for v in THERMAL:
        pdf = FPDF()
        pdf.set_creation_date(FIXED_DATE)
        pdf.set_title(f"Aurora Thermal Design Guide v{v}")
        pdf.set_auto_page_break(True, margin=20)

        def header(pdf=pdf, v=v):
            pdf.set_font("Helvetica", size=8)
            pdf.cell(0, 6, f"Aurora Thermal Design Guide v{v} - internal", new_x="LMARGIN", new_y="NEXT")

        def footer(pdf=pdf):
            pdf.set_y(-15)
            pdf.set_font("Helvetica", size=8)
            pdf.cell(0, 6, f"Page {pdf.page_no()}", align="C")

        pdf.header = header
        pdf.footer = footer
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, f"Aurora Thermal Design Guide v{v}", new_x="LMARGIN", new_y="NEXT")
        for i, (heading, paras) in enumerate(thermal_sections(v)):
            if i in (2, 4):
                pdf.add_page()  # spread sections over pages so page citations are meaningful
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 9, heading, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", size=10)
            for para in paras:
                pdf.multi_cell(0, 5, para)
                pdf.ln(3)
        pdf.output(str(OUT / f"thermal-design-guide-v{v}.pdf"))


POWER = {
    "2.0": {"suspend": "4 to 6 mA", "airplane": "15 mA", "new": None},
    "2.1": {"suspend": "3 to 5 mA", "airplane": "12 mA",
            "new": ("Deep sleep on Aurora X2",
                    "Aurora X2 supports a deep sleep state with 1.5 mA target current. It is entered after 10 minutes "
                    "of screen-off idle and exits on any wake interrupt.")},
}


def build_docx() -> None:
    import docx

    for v, p in POWER.items():
        d = docx.Document()
        d.core_properties.title = f"Aurora Power Management Integration Guide v{v}"
        d.core_properties.created = FIXED_DATE.replace(tzinfo=None)
        d.core_properties.modified = FIXED_DATE.replace(tzinfo=None)
        d.add_heading(f"Aurora Power Management Integration Guide v{v}", level=0)
        d.add_heading("Overview", level=1)
        d.add_paragraph("This guide describes how board vendors integrate pmic_core and validate suspend current. "
                        "Measurements are taken with the screen off, radios idle and USB disconnected.")
        d.add_heading("Suspend current targets", level=1)
        d.add_paragraph(f"Normal suspend current on Aurora A7 must be {p['suspend']}. In airplane mode, anything above "
                        f"{p['airplane']} is a defect and must be triaged with a wakelock dump.")
        t = d.add_table(rows=1, cols=3)
        t.rows[0].cells[0].text, t.rows[0].cells[1].text, t.rows[0].cells[2].text = "State", "A7 target", "A5 target"
        rows = [("Suspend", p["suspend"], "5 to 7 mA"), ("Airplane mode limit", p["airplane"], "18 mA")]
        for r in rows:
            cells = t.add_row().cells
            for c, val in zip(cells, r, strict=True):
                c.text = val
        d.add_heading("Wakelock debugging", level=1)
        d.add_paragraph("Use the PWR_WAKELOCK_HELD log line to identify the holder. Holders prefixed mdm_ belong to "
                        "the modem team; holders prefixed wlan_ belong to the Wi-Fi team.")
        d.add_heading("Charging", level=1)
        d.add_paragraph("Fast charging requires a USB power delivery contract. Without one, charging is limited to "
                        "5 V at 500 mA. Charger negotiation is owned by the USB team.")
        if p["new"]:
            d.add_heading(p["new"][0], level=1)
            d.add_paragraph(p["new"][1])
        d.save(str(OUT / f"power-integration-guide-v{v}.docx"))


RELEASE_NOTES = {
    "cam_isp-3.4.0-release-notes.txt": """cam_isp 3.4.0 release notes

Fixes
Fixes KI-2041: the HDR merge stage now keeps its second DDR bandwidth vote, so 4K60 HDR recording no longer times out with ISP_TIMEOUT.
Fixes a race in CAM_SOF_MISSING recovery after suspend.

Known limitations
8K30 recording can still log ISP_BUS_OVERFLOW when DDR is held at its lowest frequency. Tracked as BUG-1030.

Compatibility
Requires ddr_ctl 4.1 or later. Tested on Aurora A7 and Aurora A5.
""",
    "gfx_kmd-12.2-release-notes.txt": """gfx_kmd 12.2 release notes

Fixes
Fixes KI-3302: Vulkan pipelines with subgroup operations no longer hang the shader compiler.
Reduces GPU soft recovery time from 2 seconds to 600 ms.

Changes
The GPU hang watchdog timeout is now 1.5 seconds (was 2 seconds).

Known limitations
GFX_PAGE_FAULT during camera preview composition (BUG-1009) is not fixed in this release.
""",
}


DISTRACTORS = {
    "cam_isp-3.3.0-release-notes.txt": """cam_isp 3.3.0 release notes

Fixes
Fixes CAM_SOF_MISSING after resume on the rear sensor.
Improves low-light auto exposure convergence.

Known limitations
4K60 HDR recording can time out with ISP_TIMEOUT (KI-2041). A fix is planned for a later release.

Compatibility
Requires ddr_ctl 4.0 or later.
""",
    "gfx_kmd-12.1-release-notes.txt": """gfx_kmd 12.1 release notes

Fixes
Fixes a GFX_PAGE_FAULT when switching between OpenGL contexts.

Changes
The GPU hang watchdog timeout remains 2 seconds.

Known limitations
Large Vulkan pipelines with subgroup operations can hang the shader compiler (KI-3302).
""",
    "npu_rt-2.1-release-notes.txt": """npu_rt 2.1 release notes

Fixes
Fixes KI-7015: per-channel quantization scales are now preserved for INT8 models.

Changes
NPU_TIMEOUT default raised from 5 to 8 seconds for models larger than 200 MB.
""",
    "wlan_drv-4.8-release-notes.txt": """wlan_drv 4.8 release notes

Fixes
Fixes KI-5120: SAE handshakes are cached, so roaming between 6 GHz access points succeeds.

New
Adds WPA3 Enterprise 192-bit mode.
""",
    "KB-THM-A5.md": """---
title: Aurora A5 thermal limits
doc_type: reference
---
# Aurora A5 thermal limits

## Thresholds

Aurora A5 uses a smaller package than Aurora A7. Its governor throttles CPU and GPU clocks at 90 C and triggers an
emergency shutdown at 105 C junction temperature. Skin temperature limit is 44 C.

## Differences from Aurora A7

Aurora A5 has 8 TSENS sensors instead of 12 and no separate camera ISP thermal threshold.
""",
    "KB-CAM-003.md": """---
title: Camera low-light tuning guide
doc_type: runbook
---
# Camera low-light tuning guide

## Green tint below 10 lux

A green tint in preview and photos under very low light comes from the auto white balance falling back to its
default gains. It is tracked as BUG-1002 and is cosmetic.

## Noise reduction

Temporal noise reduction strength is reduced at high frame rates. Expect more visible noise in 4K60 recordings.
""",
    "KB-DSP-002.md": """---
title: External display and HDMI troubleshooting
doc_type: runbook
---
# External display and HDMI troubleshooting

## No signal on external displays

`DPU_HDMI_LINK_FAIL` means link training with the TV failed. Try a certified cable and a 30 Hz mode. Docks that
convert USB-C to HDMI must support DisplayPort alt mode.

## Wrong colours

Limited versus full RGB range mismatches make blacks look grey. Set the range explicitly in developer options.
""",
    "KB-MDM-002.md": """---
title: Modem logging guide
doc_type: runbook
---
# Modem logging guide

## Enabling logs

Enable modem logging from the engineering menu before reproducing. Logs are written to `/data/vendor/modem/`.
`RIL_` lines come from the radio interface layer, `MDM_` lines from the modem firmware.

## Sharing logs

Modem logs can contain the subscriber identity. Share them only through the internal tracker, never by e-mail.
""",
}


def build_txt() -> None:
    for name, body in DISTRACTORS.items():
        (OUT / name).write_text(body, encoding="utf-8")
    for name, body in RELEASE_NOTES.items():
        (OUT / name).write_text(body, encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    build_pdfs()
    build_docx()
    build_txt()
    print("corpus files:", len(list(OUT.iterdir())))
