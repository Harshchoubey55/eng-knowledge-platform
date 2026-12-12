---
id: KB-CAM-002
title: "Known issue KI-2041: ISP crash in 4K60 HDR capture"
component: CameraISP
doc_type: known_issue
---
# Known issue KI-2041: ISP crash in 4K60 HDR capture

## Symptom

The camera service crashes with `ISP_TIMEOUT` followed by a camera HAL restart when recording 4K at 60 fps with HDR
enabled. Preview at the same mode is unaffected. Reproduces on Aurora A7 at roughly 40 percent of attempts.

## Root cause

The HDR merge stage of the ISP requests a second DDR bandwidth vote that is dropped by `cam_isp` versions before
3.4.0. The ISP then starves and times out.

## Workaround and fix

Workaround: disable HDR for 4K60 or record at 4K30. The fix shipped in `cam_isp` 3.4.0. Reports against 3.4.0 or
later with the same signature are a regression, not a duplicate, and must be triaged as new.
