# test_utils.py
# quick checks for aadhaar masking

from utils import mask_aadhaar


def test_dashes():
    txt = "Aadhaar: 1234-5678-9012"
    out = mask_aadhaar(txt)
    assert out == "Aadhaar: XXXX-XXXX-9012"


def test_spaces():
    txt = "ID 1234 5678 0000 linked"
    out = mask_aadhaar(txt)
    assert out == "ID XXXX-XXXX-0000 linked"
