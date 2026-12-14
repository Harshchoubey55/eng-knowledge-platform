from ekp.knowledge.ontology import Ontology

onto = Ontology()


def top(text):
    return onto.rank_components(text)[0].component


def test_ontology_validates():
    report = onto.validate()
    assert report.conforms, report.render()


def test_signature_prefix_routes():
    assert top("Kernel log shows ISP_TIMEOUT") == "CameraISP"
    assert top("camera app crashes, GFX_PAGE_FAULT") == "GPU"  # the signature beats the camera alias


def test_exact_signature_overrides_prefix_of_logging_stage():
    ranked = onto.rank_components("After the OTA the bootloader log stops at BOOT_DDR_TRAIN")
    assert ranked[0].component == "DDR"
    boot = next(c for c in ranked if c.component == "Boot")
    assert not any("prefix" in e for e in boot.evidence), "Boot gets no prefix credit for an exactly-owned signature"
    assert top("Boot loop, BOOT_ABL_HASH_FAIL") == "Boot", "other BOOT_ signatures still go to Boot"


def test_holder_prefix_routes_generic_wakelock_signature():
    assert top("PWR_WAKELOCK_HELD held by mdm_ctl after airplane mode") == "Modem"
    assert top("PWR_WAKELOCK_HELD, holder: wlan_scan") == "WLAN"
    assert top("PWR_WAKELOCK_HELD held by sensorhub_svc") == "Power"


def test_failure_mode_and_platform_detection():
    assert onto.detect_failure_mode("the game freezes on the loading screen") == "Hang"
    assert onto.detect_platform("seen on Aurora X2 only") == "Aurora X2"
    assert onto.detect_platform("similar issue") is None


def test_duplicate_exact_signature_is_a_violation(tmp_path):
    from ekp.knowledge.ontology import ONTOLOGY_PATH, SHAPES_PATH

    bad = tmp_path / "bad.ttl"
    bad.write_text(ONTOLOGY_PATH.read_text().replace('tri:signaturePrefix "BOOT_" , "ABL_" ;',
                                                     'tri:signaturePrefix "BOOT_" , "ABL_" ;\n'
                                                     '    tri:signature "BOOT_DDR_TRAIN" ;'))
    report = Ontology(bad, SHAPES_PATH).validate()
    assert not report.conforms
    assert any("BOOT_DDR_TRAIN is claimed by" in v for v in report.violations)
