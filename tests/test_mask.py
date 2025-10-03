from utils import mask_aadhaar


def test_mask_with_dashes():
    text = "Aadhaar: 1234-5678-9012"
    masked = mask_aadhaar(text)
    assert masked == "Aadhaar: XXXX-XXXX-9012"


def test_mask_with_spaces():
    text = "ID 1234 5678 0000 linked"
    masked = mask_aadhaar(text)
    assert masked == "ID XXXX-XXXX-0000 linked"