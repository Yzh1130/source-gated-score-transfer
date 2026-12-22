import numpy as np
import pytest
import torch
from test_r17_archives import archive
from tools.p4.r31 import parity


def test_premise(tmp_path):
    a, b = tmp_path/"s1", tmp_path/"f"
    torch.save({"model": {"w": torch.ones(3)}}, a)
    state = {"w": torch.ones(3), "fusion_module.a": torch.zeros(3)}
    torch.save({"model": state}, b)
    assert parity.parameters(a, b) is None
    state["w"][0] = 0
    torch.save({"model": state}, b)
    reason = parity.parameters(a, b)
    assert reason and not parity.decision({"101": dict(reason=reason, features={"k": dict(ok=False)})})["excluded"]


@pytest.mark.parametrize("kind", ["same", "identity", "feature"])
def test_features(tmp_path, kind):
    a, b = tmp_path/"s1.npz", tmp_path/"f.npz"
    z = archive(9, 10)
    np.savez(a, **z)
    if kind == "identity":
        z["clean/img_pids"][[0, 4]] = z["clean/img_pids"][[4, 0]]
    if kind == "feature":
        z["ir_noise_010/f_ir"][3] *= -1
    np.savez(b, **z)
    features = parity.compare(a, b)
    assert len(features) == 12
    result = parity.decision({"101": dict(reason=None, features=features)})
    assert result["excluded"] == ([] if kind == "same" else ["dcalignf", "vitl"])


def test_camera_alignment(tmp_path):
    root = tmp_path.resolve()
    gallery = root/"features.npz"
    z = archive(7, 10)
    np.savez(gallery, **z)
    labels = ["cam1", "cam2"]*18
    meta = dict(gallery_raw_pids=parity.core.raw_gallery(z).tolist(),
                query_raw_pids=z["clean/query_raw_pids"].tolist(), gallery_cameras=labels)
    parity.replay.old.save(root/"p4_r18_out/exports/r201_test_s101/item_meta.json", meta)
    cams = root/"p4_r18_out/feats/cams_s101.npz"
    cams.parent.mkdir()
    np.savez(cams, test_cams=labels)
    parity.cameras(root, 101, gallery)
    np.savez(cams, test_cams=labels[::-1])
    with pytest.raises(ValueError):
        parity.cameras(root, 101, gallery)
