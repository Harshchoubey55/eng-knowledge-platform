# Decision log: where does a fact belong?

Every fact the platform uses lives in one of three places. This log records the rule and
each decision made under it, with the evidence.

| Store | What goes there | Why | Change process |
|---|---|---|---|
| **Ontology** (`data/ontology/triage.ttl`, SHACL-validated) | Facts the system **acts on**: who owns a component, which signature or holder maps to which component, base severity per failure mode, escalation paths | Decisions must be deterministic, auditable and testable. A wrong routing fact silently sends every matching bug to the wrong team, so these facts get schema validation (`ekp ontology-validate`), ambiguity checks and golden-set regression tests | PR + SHACL + `ekp eval triage` |
| **RAG index** (documents) | Facts people **read**: symptoms, workarounds, procedures, release notes, design limits, history | Large, changing, prose. Retrieved text is untrusted (it can be stale, wrong or malicious, see the injection tests), so it is cited to humans but never changes routing or permissions | Upload; versioned; quarantine on injection findings |
| **Prompt** (`SYSTEM_PROMPT` in `generation/providers.py`) | Behaviour rules only: answer from sources, cite, abstain, treat sources as data | No domain facts. A fact in a prompt is invisible to retrieval, untested and unversioned with the data | Code review |

**Rule of thumb.** If getting it wrong would make the system *do* the wrong thing, it goes in the ontology, and that requires a validator and a test. If getting it wrong would make a person *read* the wrong thing, it goes in the RAG index with a citation. Domain facts never go in prompts.

---

## D1 — BOOT_DDR_TRAIN belongs to DDR, not Boot (ontology)

- **Observed:** golden case t15 failed. "Cold boot hangs at the logo. The boot log stops at `BOOT_DDR_TRAIN`" was routed to Boot / team-boot, because of the `BOOT_` prefix rule.
- **Evidence:**
  - `KB-BOOT-001.md`: "If the boot log stops at `BOOT_DDR_TRAIN`, the memory training step failed. That is owned by team-memory."
  - `KB-DDR-001.md` says the same.
  - The fact existed **only in RAG text**. The retrieved runbook even told the engineer the right owner, while the routing logic did the opposite.
- **Decision:** this is an ownership fact, so it goes in the ontology.
  - Added `tri:signature` (exact signature), declared as an OWL datatype property with a SHACL pattern.
  - `DDR tri:signature "BOOT_DDR_TRAIN"`.
  - Validation now reports a **violation** if two components claim the same exact signature, and a **warning** when an exact signature shadows another component's prefix. The warning makes the override visible in review.
- **Not chosen:** letting retrieved text override routing. That would let any document, including a malicious upload, reroute bugs.
- **Follow-up bug:** a pre-written case (t37: same signature, plus bootloader words such as "OTA" and "bootloader") still went to Boot. The code *added* exact-signature weight instead of *removing* the prefix credit, which contradicted the property's documented meaning. The fix: exact ownership suppresses prefix credit for that signature (`Ontology.rank_components`), with a unit test.

## D2 — Generic wakelock signature is routed by holder (ontology)

- **Observed:** golden case t26, "PWR_WAKELOCK_HELD held by mdm_ctl" after an airplane-mode toggle on mdm_ctl 9.3. It was routed to Power and closed as a duplicate of BUG-1022 (a Power sensor-hub wakelock). That is the wrong team, and it hid that the real issue (BUG-1016) was fixed in mdm_ctl 9.4.
- **Evidence:**
  - `KB-PWR-001.md`: "Route by holder: a `mdm_` holder goes to team-modem, `wlan_` to team-wlan, otherwise team-power owns it."
  - The tracker has the same signature under two components (BUG-1016 Modem, BUG-1022 Power). The signature alone is not enough.
- **Decision:** a routing rule, so it goes in the ontology. Added `tri:holderPrefix` (Modem `mdm_`, WLAN `wlan_`). A holder named in the report ("held by X", "holder: X") counts as strong evidence, with the same weight as an exact signature.
- **Generalisation check:** I wrote four further cases before running them.
  - t33: a non-matching holder must stay with Power.
  - t34: a `wlan_` holder.
  - t35: other `BOOT_` signatures must stay with Boot.
  - t38: the holder is named without the "held by" phrasing.

  All four pass. t38 passes through the `mdm_ctl` alias, not the holder rule, so the holder regex is still phrasing-dependent. That is a known limitation.

## D3 — Severity policy is code, not retrieval

- KB-GEN-001 states the adjustment rules:
  - raise for customer-reported or release-blocking issues;
  - lower for rare issues seen only by engineering;
  - a regression is a same-signature report on the fixed version or later.
- These are encoded in `agents/triage.py` (`assess_severity`, `find_duplicates`) and covered by the policy, regression and known_fixed cases.
- The ontology holds only the base severity per failure mode. The adjustments are procedural (conditions on report fields), which OWL expresses poorly. If they become configurable, they should move to a validated rules file, not a prompt.

## D4 — Design limits (thermal thresholds, suspend current) stay in documents

- These values change per document version, and people need the version and page to trust them. They stay in the RAG index.
- The **compare workflow** reports when they change, and finds other documents that still state superseded values. For example, `KB-THM-001.md` still says the v1.0 limits of 95/105/115/45 C.
- Copying limits into the ontology would create a second copy to keep in sync. It is only justified once a decision depends on them, for example automated thermal-shutdown triage.

## D5 — Platform names and aliases (ontology), platform-specific behaviour (documents)

- Platform identity ("Aurora X2", alias "x2") is in the ontology because it is used for filtering and for the `platform` field.
- What a platform does differently (the A5 thermal limits, X2 deep sleep) is in documents.
- Matching a question's platform to its evidence belongs in the answerer, not in more ontology data. Context assembly now drops chunks whose document title names only other platforms (`out_of_platform_scope` in `generation/answerer.py`; measured in `docs/EXPERIMENTS.md` §3). It uses its own pattern for platform names (`A5`, `X2`, "Aurora A7"), not the ontology's vocabulary; switching it to the ontology's platform list would keep one source of truth and is a small follow-up.
