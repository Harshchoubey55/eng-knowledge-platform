---
id: KB-DSP-001
title: "Known issue KI-3110: display flicker at 120 Hz with VRR"
component: Display
doc_type: known_issue
---
# Known issue KI-3110: display flicker at 120 Hz with VRR

## Symptom

Visible flicker on low-brightness grey screens when the panel runs at 120 Hz with variable refresh rate enabled.
Logs show `DSI_CLK_JITTER` warnings. Only panels from vendor "Lumen" are affected.

## Root cause and fix

DSI clock jitter during refresh-rate switches. Fixed in `dpu_drm` 5.1 by pinning the DSI PLL during VRR
transitions. Workaround: set a fixed 90 Hz refresh rate.

## Not this issue

Corrupted or torn frames that also appear in screenshots are a GPU composition problem, not a display problem;
screenshots are taken before the display engine. Route those to team-graphics.
