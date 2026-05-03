from aiops.core.masking import Masker


def test_mask_block_id_and_ip():
    m = Masker(enabled=True)
    out = m.mask("Receiving block blk_-123 from 10.0.0.1")
    assert "<BLOCK>" in out
    assert "<IP>" in out
    assert "blk_-123" not in out


def test_disabled_masker_passthrough():
    m = Masker(enabled=False)
    assert m.mask("blk_999 1.2.3.4") == "blk_999 1.2.3.4"
