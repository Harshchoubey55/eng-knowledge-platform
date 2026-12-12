---
id: KB-CAM-001
title: Camera ISP debug runbook
component: CameraISP
doc_type: runbook
---
# Camera ISP debug runbook

## Signatures and what they mean

`ISP_TIMEOUT` is raised when the ISP pipeline does not signal frame-done within 200 ms. It almost always means the
sensor stopped streaming or the ISP clock was gated early. `CAM_SOF_MISSING` means no start-of-frame interrupt
arrived from the sensor; check the MIPI CSI lane configuration before blaming the ISP. `ISP_BUS_OVERFLOW` indicates
the ISP write master could not drain to DDR fast enough, which points at memory bandwidth voting, not at the ISP.

## First response

1. Capture the kernel log with `cam_isp` debug level 3 enabled.
2. Record the sensor mode (resolution, frame rate, HDR on or off).
3. Note whether the failure happens on preview only or also on capture.
4. Attach the `isp_dump` register snapshot that is written to `/data/vendor/camera/` on timeout.

## When to involve other teams

If `ISP_BUS_OVERFLOW` appears together with DDR frequency drops, loop in team-memory. If the device also gets hot,
loop in team-thermal: the ISP clock is the first thing the thermal governor throttles.
