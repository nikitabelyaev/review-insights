import pytest

from app.masking import find_leftover_pii, mask_text


@pytest.mark.parametrize(
    "text",
    [
        "reach me at jane.doe@example.com",
        "call (555) 123-4567",
        "call 555-123-4567",
        "call 555.123.4567",
        "call +1 555 123 4567",
    ],
)
def test_contact_details_are_masked(text):
    masked = mask_text(text).text
    assert "[EMAIL]" in masked or "[PHONE]" in masked
    assert find_leftover_pii(masked) == []


@pytest.mark.parametrize(
    "text, expected",
    [
        ("My name is Jane Doe and I love it", "My name is [NAME] and I love it"),
        ("Dr. Patel recommended it", "Dr. [NAME] recommended it"),
        ("Great kettle. Thanks, Sarah", "Great kettle. Thanks, [NAME]"),
        ("Great kettle. - John D.", "Great kettle. - [NAME]"),
    ],
)
def test_names_in_predictable_places(text, expected):
    assert mask_text(text).text == expected


def test_known_reviewer_name_is_masked_anywhere():
    r = mask_text("Jane here. Okafor family approved!", known_names=["Jane Okafor"])
    assert r.text == "[NAME] here. [NAME] family approved!"
    assert r.counts["name"] == 2


def test_known_name_that_is_also_a_word_only_matches_capitalised():
    r = mask_text("Will here. I will buy again, and I hope you do too.", known_names=["Will Hope"])
    assert r.text == "[NAME] here. I will buy again, and I hope you do too."


def test_known_name_given_in_lowercase_still_matches():
    r = mask_text("Jane here, JANE again.", known_names=["jane okafor"])
    assert r.text == "[NAME] here, [NAME] again."


def test_numbers_that_are_not_phones_are_kept():
    text = "Paid $129.99 in 2024, 5 stars, boils in 3 minutes, order 12345"
    assert mask_text(text).text == text


def test_lowercase_after_lead_in_is_not_a_name():
    text = "my name is not important. Best kettle ever."
    assert mask_text(text).text == text


def test_counts():
    r = mask_text("My name is Ann Lee, ann@x.io, 555-123-4567, ann@y.io")
    assert r.counts == {"name": 1, "email": 2, "phone": 1}


def test_known_limitation_free_text_names_are_missed():
    # Documented trade-off: regex can't tell "Sarah" from any other capitalised word.
    # A named-entity recognizer (e.g. Presidio) would be the next step.
    assert "Sarah" in mask_text("Sarah at the front desk was great").text
