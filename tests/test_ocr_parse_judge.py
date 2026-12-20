from docintel.judge import deterministic_score, parse_judge_json
from docintel.ocr import _parse_tesseract_tsv, _split_into_words


def _tsv_row(level, page, block, par, line, word, left, top, width, height, conf, text):
    return "\t".join([str(level), str(page), str(block), str(par), str(line), str(word), str(left), str(top), str(width), str(height), str(conf), text])


def test_parse_tesseract_tsv_groups_words_into_lines():
    rows = [
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext",
        _tsv_row(5, 1, 1, 1, 1, 1, 50, 100, 40, 24, 91.5, "Item"),
        _tsv_row(5, 1, 1, 1, 1, 2, 300, 100, 45, 24, 88.0, "Date"),
        _tsv_row(5, 1, 1, 1, 1, 3, 700, 101, 70, 24, 95.0, "Amount"),
        _tsv_row(5, 1, 1, 1, 2, 1, 50, 150, 80, 24, 80.0, "Taxi"),
        _tsv_row(5, 1, 1, 1, 2, 2, 300, 150, 90, 24, 93.0, "2026-03-16"),
        _tsv_row(5, 1, 1, 1, 2, 3, 700, 150, 60, 24, 90.0, "64.00"),
    ]
    lines = _parse_tesseract_tsv("\n".join(rows))
    assert [ln.text for ln in lines] == ["Item Date Amount", "Taxi 2026-03-16 64.00"]
    assert lines[0].x0 == 50 and lines[0].x1 == 770
    assert lines[1].words[1].text == "2026-03-16"
    assert lines[0].conf is not None and 0.9 <= lines[0].conf <= 0.96


def test_split_into_words_fits_line_box():
    words = _split_into_words("Amount Requested: USD 1,284.50", 50.0, 100.0, 450.0, 120.0, 0.9)
    assert [w.text for w in words] == ["Amount", "Requested:", "USD", "1,284.50"]
    assert words[0].x0 == 50.0
    assert words[0].x1 <= words[1].x0 <= words[2].x0 <= words[3].x0
    assert words[-1].x1 <= 450.0 + 1e-6
    assert all(w.y1 > w.y0 for w in words)


def test_parse_judge_json_robust():
    assert parse_judge_json('{"verdict": "correct", "score": 1, "reason": "ok"}')["score"] == 1
    assert parse_judge_json('Here is my grade:\n{"verdict":"incorrect","score":0,"reason":"wrong value"}')["verdict"] == "incorrect"
    assert parse_judge_json("no json at all")["score"] == 0
    assert parse_judge_json('{"verdict":"correct","score":0}')["score"] == 1


def test_deterministic_score_facts_and_model_lists():
    assert deterministic_score("fact", "1500 operating hours", "1500 operating hours")["correct"] is True
    assert deterministic_score("fact", "1500 operating hours", "1000 operating hours")["correct"] is False
    assert deterministic_score("fact", "14.6 bar", "14.6 bar.")["correct"] is True
    assert deterministic_score("collision", "NX-593 and NX-636", "NX-636 and NX-593")["correct"] is True
    assert deterministic_score("collision", "NX-593 and NX-636", "NX-593 and NX-594")["correct"] is False
    assert deterministic_score("chapter_threshold", "NX-427, NX-431, NX-432, NX-435", "NX-427, NX-431, NX-432")["correct"] is False
