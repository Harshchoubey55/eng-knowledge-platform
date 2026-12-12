---
id: KB-VID-001
title: "Known issue KI-8120: AV1 10-bit decode corruption"
component: VideoCodec
doc_type: known_issue
---
# Known issue KI-8120: AV1 10-bit decode corruption

## Symptom

Green blocks or garbled macroblocks when playing AV1 10-bit HDR streams. The decoder logs
`VDEC_ERR_BITSTREAM` at the corrupted frames. 8-bit streams play correctly.

## Fix

Film-grain synthesis parameters were misparsed in `vidc` before 7.3. Fixed in `vidc` 7.3. Reports on 7.3 or later
should be treated as a new issue.

## Encoder note

`VENC_RC_OVERFLOW` during video recording is a rate-control overflow and is usually S3: the recording continues
with a bitrate spike.
