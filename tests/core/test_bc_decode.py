import numpy as np
import pytest
import torch

from gym_donkeycar.envs.bc_decode import ExpectDecode


@pytest.mark.parametrize("parameter", ["n_steer", "n_thr"])
@pytest.mark.parametrize("value", [0, -1, 1.5, "2", True, False, None])
def test_expect_decode_rejects_invalid_bin_counts(parameter, value):
    kwargs = {parameter: value}
    with pytest.raises(ValueError, match=parameter):
        ExpectDecode(in_features=4, **kwargs)


def test_expect_decode_accepts_positive_integer_bin_counts():
    module = ExpectDecode(in_features=4, n_steer=np.int64(1), n_thr=np.int64(1))
    output = module(torch.zeros(3, 4))
    assert output.shape == (3, 2)
    assert torch.isfinite(output).all()
