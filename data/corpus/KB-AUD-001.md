---
id: KB-AUD-001
title: Audio DSP crash and crackling guide
component: AudioDSP
doc_type: runbook
---
# Audio DSP crash and crackling guide

## ADSP subsystem restart

`ADSP_SSR` means the audio DSP crashed and restarted; all audio stops for about 2 seconds. Collect the ADSP ramdump.

## Crackling on speaker

Crackling on the speaker at high volume with `AUD_XRUN` underrun messages is a buffer sizing issue in
`adsp_audio`. Usually S3.

## Microphone silent after a call

After a voice call ends, the microphone may stay muted for other apps because the call path does not release the
mic route. Logs show `AUD_ROUTE_BUSY`. Owner is team-audio.
