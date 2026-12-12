---
id: KB-MDM-001
title: Modem call drops and subsystem restarts
component: Modem
doc_type: runbook
---
# Modem call drops and subsystem restarts

## Call drops during handover

Voice calls that drop during NR to LTE handover log `RIL_CALL_DROP_HO`. Collect the modem QXDM-style log, the
network operator and the cell IDs. Handover drops on a single operator are usually network configuration.

## Modem subsystem restart (SSR)

`MDM_SSR` indicates the modem processor crashed and was restarted. The phone loses service for about 5 seconds.
SSR is S2; repeated SSR within an hour is escalated to connectivity-leads.

## Known issue KI-6007: SIM not detected after hot swap

On Aurora A5, `mdm_ctl` before 9.2 misses the SIM card-detect interrupt after a hot swap. Fixed in 9.2.
