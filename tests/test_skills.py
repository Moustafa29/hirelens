from app.services.skills import normalize_skill, normalize_skills


def test_aliases_map_to_one_name():
    assert normalize_skill("pytorch") == "PyTorch"
    assert normalize_skill("Torch") == "PyTorch"
    assert normalize_skill("sklearn") == "scikit-learn"
    assert normalize_skill("Postgres") == "PostgreSQL"


def test_bracketed_details_are_ignored():
    assert normalize_skill("TensorRT (FP16/INT8)") == "TensorRT"


def test_unknown_skills_are_kept_as_written():
    assert normalize_skill("  Tesseract OCR ") == "Tesseract OCR"


def test_duplicates_removed_in_order():
    assert normalize_skills(["PyTorch", "python", "pytorch", "Docker", "docker"]) == ["PyTorch", "Python", "Docker"]
