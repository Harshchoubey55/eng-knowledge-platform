---
id: KB-WLAN-001
title: Wi-Fi disconnect triage and DFS behaviour
component: WLAN
doc_type: runbook
---
# Wi-Fi disconnect triage and DFS behaviour

## DFS channel disconnects

On DFS channels (52-144 in 5 GHz) the access point must vacate the channel after a radar event. Clients see a
disconnect with reason code 7 and log `WLAN_DFS_CSA`. This is expected behaviour if the AP sends a channel switch
announcement; it is a bug only if the device fails to follow the announcement and stays disconnected.

## Firmware crashes

`WLAN_FW_CRASH` means the Wi-Fi firmware asserted. Collect the firmware dump from `/data/vendor/wifi/` and the
`wlan_drv` version. Firmware crashes are S2 when they reproduce more than once per day.

## Known issue KI-5120: roaming failure on 6 GHz

Roaming between two 6 GHz access points fails with `WLAN_ROAM_AUTH_FAIL` on `wlan_drv` before 4.8 because the
SAE handshake is not cached. Fixed in `wlan_drv` 4.8.
