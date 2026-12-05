"""Export the official 2023 MobRecon checkpoint for AirFinger comparison.

Requires the upstream HandMesh demo dependencies, downloaded official checkpoint,
and a locally licensed MANO_RIGHT.pkl. Do not redistribute the resulting model
unless the checkpoint and MANO terms permit it.
"""
import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import pickle
import numpy as np
import torch

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--handmesh", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--mano", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("mobrecon-airfinger.onnx"))
    a = p.parse_args()
    root, ckpt, mano, out = [v.resolve() for v in (a.handmesh, a.checkpoint, a.mano, a.out)]
    sys.path.insert(0, str(root))
    os.chdir(root)
    from cmr.models.mobrecon_densestack import MobRecon
    from utils.read import spiral_tramsform
    from cmr.datasets.FreiHAND.kinematics import MANOHandJoints, MPIIHandJoints
    cfg = SimpleNamespace(out_channels=[32,64,128,256], dsconv=False)
    indices, _, up, _ = spiral_tramsform(str(root/"template/transform.pkl"),
        str(root/"template/template.ply"), [2]*4, [9]*4, [1]*4)
    up = [(*u.coalesce().indices(), u.coalesce().values()) for u in up]
    model = MobRecon(cfg, indices, up)
    # Only load checkpoint and pickle files from trusted official sources.
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    model.eval()
    with mano.open("rb") as f:
        obj = pickle.load(f, encoding="latin1")
    reg = np.zeros((21,778), dtype=np.float32)
    reg[:16] = obj["J_regressor"].toarray()
    for j,v in {16:333,17:444,18:672,19:555,20:744}.items():
        reg[j,v] = 1
    order = [MANOHandJoints.labels.index(k) for k in MPIIHandJoints.labels]
    class Export(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.register_buffer("reg", torch.from_numpy(reg[order].copy()))
        def forward(self, image):
            pred = self.model(image)
            mesh = pred["mesh_pred"]
            if isinstance(mesh, (list,tuple)):
                mesh = mesh[0]
            return torch.matmul(self.reg, mesh), pred["uv_pred"]
    wrapper = Export().eval()
    x = torch.zeros(1,3,128,128)
    with torch.no_grad():
        joints, uv = wrapper(x)
    assert joints.shape == (1,21,3) and uv.shape == (1,21,2)
    out.parent.mkdir(parents=True,exist_ok=True)
    torch.onnx.export(wrapper,x,str(out),input_names=["image"],
        output_names=["joints","uv"],opset_version=17,dynamo=False)
    import onnx
    import onnxruntime as ort
    onnx.checker.check_model(str(out))
    sess = ort.InferenceSession(str(out),providers=["CPUExecutionProvider"])
    # Verify numerical parity on both zero and random inputs.
    for arr in [x, torch.rand_like(x)*2-1]:
        with torch.no_grad():
            ref = wrapper(arr)
        got = sess.run(None, {"image":arr.numpy()})
        for name, expected, actual in zip(["joints","uv"],ref,got):
            np.testing.assert_allclose(actual,expected.numpy(),rtol=1e-3,atol=1e-4,
                                       err_msg=name)
    print("Export and ONNX Runtime parity check passed:",out)

if __name__ == "__main__":
    main()
