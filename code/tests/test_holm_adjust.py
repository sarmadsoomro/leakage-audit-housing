"""Tests for the Holm (1979) adjustment against hand-computed values."""
import numpy as np

from code.holm_adjust import holm


def test_holm_hand_computed():
    # sorted .005,.01,.03,.04 -> 4*.005=.02, 3*.01=.03, 2*.03=.06, max(.06,1*.04)=.06
    assert np.allclose(holm([.01, .04, .03, .005]), [.03, .06, .06, .02], atol=1e-15)


def test_holm_caps_at_one_and_is_monotone():
    assert np.allclose(holm([.4, .6, .5]), [1.0, 1.0, 1.0], atol=1e-15)  # 3*.4=1.2 -> 1
    assert np.allclose(holm([.2, .3]), [.4, .4], atol=1e-15)  # 2*.2=.4, max(.4,.3)=.4
