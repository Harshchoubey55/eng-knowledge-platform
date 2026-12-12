---
id: KB-PWR-001
title: Battery drain triage
component: Power
doc_type: runbook
---
# Battery drain triage

## Measuring drain

Report drain as milliamps in suspend, not as percent per hour. Normal suspend current on Aurora A7 is 4-6 mA.
Above 15 mA in airplane mode is a bug.

## Wakelocks

`PWR_WAKELOCK_HELD` with a holder name tells you who is keeping the system awake. Route by holder: a `mdm_`
holder goes to team-modem, `wlan_` to team-wlan, otherwise team-power owns it.

## Known issue KI-4002: modem wakelock after airplane mode

Toggling airplane mode on and off leaves the `mdm_ctl` wakelock held, so the device never suspends and drains about
8 percent per hour. Fixed in `mdm_ctl` 9.4. Owner: team-modem, even though the symptom is battery drain.
