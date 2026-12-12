---
id: KB-GEN-001
title: Triage process and severity guide for humans
component: General
doc_type: process
---
# Triage process and severity guide

## Severity definitions

S1: data loss, corruption, unrecoverable device or security exposure. S2: crash, hang or loss of a core function.
S3: degraded function, performance or power regression. S4: cosmetic.

## Adjustments

Raise severity by one level when the issue is customer-reported or blocks a release. Lower it by one level when
it reproduces rarely (once, or less than 10 percent of attempts) and nobody outside engineering has seen it.

## Duplicates and regressions

A report is a duplicate when it matches an existing issue's component and signature. If the existing issue is
fixed and the report is on the fixed driver version or later, it is a regression: file it as new and link it.
