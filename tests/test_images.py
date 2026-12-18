"""Photo identification: prepared and switched off; the evidence path shown with a synthetic analyzer (offline)."""

import pytest

from app.domain.images import DisabledImageAnalyzer, ImageAnalysisResult, ImageInput, ImageUnavailable, Reading, \
    analyzer_for
from app.domain.observations import Observation, from_image, merge
from app.tools import build_registry
from config import Config


def test_the_flags_are_off_by_default_and_the_analyzer_is_disabled():
    assert Config.ENABLE_IMAGE_RECOGNITION is False and Config.ENABLE_OCR is False
    analyzer = analyzer_for(False, False)
    assert isinstance(analyzer, DisabledImageAnalyzer) and not analyzer.available()
    with pytest.raises(ImageUnavailable):
        analyzer.analyze([ImageInput(ImageInput.new_ref())])
    assert isinstance(analyzer_for(True, True), DisabledImageAnalyzer)  # flags alone do not invent an analyzer


def test_the_photo_tool_is_registered_but_never_offered_while_unavailable():
    registry = build_registry()
    assert registry.get("analyze_photo") is not None
    assert "analyze_photo" not in registry.enabled({}, {"image_recognition": False})
    assert "analyze_photo" in registry.enabled({}, {"image_recognition": True})


def test_photo_references_are_opaque_and_checked():
    image = ImageInput(ImageInput.new_ref(), media_type="image/gif", size_bytes=9 * 1024 * 1024,
                       width=6000, height=5000)
    assert image.ref.startswith("img_") and len(image.ref) > 12
    assert image.problems() == ["only JPEG, PNG or WebP", "larger than 8 MB", "more than 24 megapixels"]


def test_the_photo_method_and_direct_submissions_are_refused(chat):
    from app.agent.service import ChatStateError

    chat.choose()
    with pytest.raises(ChatStateError, match="not available"):
        chat.service.choose_method("user-1", chat.id, "photo")  # the photo method stays refused (unavailable)
    with pytest.raises(ImageUnavailable):
        chat.service.submit_photo("user-1", chat.id)


class SyntheticAnalyzer:
    """A fake for offline checks of the evidence path only: it 'reads' fixed values, never real pixels."""

    name = "synthetic"

    def available(self):
        return True

    def analyze(self, images):
        return ImageAnalysisResult(readings=[Reading("year", "1998", 0.9, "obverse"),
                                             Reading("country", "Ukraine", 0.8, "obverse")],
                                   ocr_text=["НАЦІОНАЛЬНИЙ БАНК УКРАЇНИ"], provenance="synthetic test analyzer")


def test_photo_readings_join_the_customers_words_and_conflicts_are_kept():
    readings = from_image(SyntheticAnalyzer().analyze([ImageInput(ImageInput.new_ref())]), turn=2)
    customer = [Observation("year", "1993", "customer", turn=1), Observation("country", "Russia", "customer",
                                                                                negative=True, turn=1)]
    merged = merge(customer + readings)
    assert merged.facts["year"].value == "1993"  # the customer's words win
    assert merged.needs_clarification() and merged.conflicts[0]["other"]["value"] == "1998"  # ...but 1998 is asked
    assert merged.facts["country"].value == "Ukraine" and merged.excluded["country"] == ["Russia"]
    assert merged.facts["text"].source == "ocr"


def test_a_later_customer_statement_corrects_an_earlier_one_without_a_conflict():
    merged = merge([Observation("year", "1993", "customer", turn=1), Observation("year", "1995", "customer", turn=3)])
    assert merged.facts["year"].value == "1995" and not merged.conflicts


def test_weak_readings_are_hints_not_questions():
    merged = merge([Observation("year", "1993", "customer"), Observation("year", "1998", "image", confidence=0.3)])
    assert not merged.conflicts
