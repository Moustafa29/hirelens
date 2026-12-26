from eval.calibrate import best_thresholds, load_pairs, predict, summarise, total_cost

ROWS = [
    {"label": "strong", "similarity": 0.91},
    {"label": "strong", "similarity": 0.86},
    {"label": "partial", "similarity": 0.78},
    {"label": "partial", "similarity": 0.74},
    {"label": "none", "similarity": 0.62},
    {"label": "none", "similarity": 0.55},
]


def test_predict_bands():
    assert predict(0.9, 0.8, 0.7) == "strong"
    assert predict(0.75, 0.8, 0.7) == "partial"
    assert predict(0.5, 0.8, 0.7) == "none"


def test_false_credit_costs_more_than_a_miss():
    none_as_strong = total_cost([{"label": "none", "similarity": 0.9}], 0.8, 0.7)
    strong_as_none = total_cost([{"label": "strong", "similarity": 0.5}], 0.8, 0.7)
    assert none_as_strong > strong_as_none


def test_best_thresholds_separate_clean_data():
    strong, partial, cost = best_thresholds(ROWS)
    assert cost == 0
    assert 0.78 < strong <= 0.86 and 0.62 < partial <= 0.74
    assert summarise(ROWS, strong, partial)["accuracy"] == 1.0


def test_labelled_pairs_file_is_balanced_and_valid():
    pairs = load_pairs()
    labels = [p["label"] for p in pairs]
    assert set(labels) == {"strong", "partial", "none"}
    assert labels.count("strong") == labels.count("partial") == labels.count("none")
    assert all(p["job_skill"] and p["cv_evidence"] for p in pairs)


def test_judge_prompt_examples_are_not_in_the_eval_set():
    from app.services.skill_judge import JUDGE_PROMPT

    for p in load_pairs():
        assert f'"{p["job_skill"]}"' not in JUDGE_PROMPT, p
        assert f'"{p["cv_evidence"]}"' not in JUDGE_PROMPT, p
