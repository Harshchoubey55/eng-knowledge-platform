---
id: KB-BT-001
title: Bluetooth pairing and audio stutter guide
component: Bluetooth
doc_type: runbook
---
# Bluetooth pairing and audio stutter guide

## LE Audio pairing failures

Pairing with LE Audio earbuds fails with `BT_SMP_PAIRING_FAILED` when the earbuds request a feature the
`bt_hci` stack does not advertise. Check the earbud model against the interoperability list before filing.

## A2DP stutter and Wi-Fi coexistence

Audio stutter over A2DP while Wi-Fi is active on 2.4 GHz is usually a coexistence issue. Logs show
`BT_COEX_PREEMPT`. Ask the reporter whether stutter stops when Wi-Fi is switched to 5 GHz; if it does, the owner is
still team-bt (the coexistence arbiter lives in the Bluetooth controller), with team-wlan as a reviewer.
