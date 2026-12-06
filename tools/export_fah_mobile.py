"""Experimental Android-friendly FAH-S direct pose-head export.

Uses the upstream full-pose Core ML wrapper (not encoder-only TensorRT export).
Run inside FAH's Python environment after downloading its official assets.
Research/non-commercial weights: keep the generated ONNX private.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fah", type=Path, required=True, help="Official FAH checkout")
    p.add_argument("--out", type=Path, default=Path("fah-s-airfinger.onnx"))
    p.add_argument("--weights", type=Path, default=Path.home()/".cache/fah/weights")
    p.add_argument("--sam3d", type=Path, default=Path.home()/".cache/fah/sam-3d-body-dinov3")
    a = p.parse_args()
    root = a.fah.resolve()
    sys.path.insert(0, str(root))
    # Use upstream wrapper and its documented crop/ray/CLIFF interface.
    import importlib.util
    spec = importlib.util.spec_from_file_location("fah_pose_export_upstream", root/"scripts/build_coreml.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from bench.methods.fah import FAHMethod
    ck = a.sam3d/"model.ckpt"
    m = FAHMethod(checkpoint=str(ck), base_weights=ck.exists(), device="cpu",
                  fast_det=True, finetune_ckpt=str(a.weights/"fah-s/model.pt"),
                  detector_weights=str(a.weights/"shared/detector.pt"))
    est = m.est
    assert est.student is not None and getattr(est.model,"kp_only",False)
    assert getattr(est.model,"mano_head",None) is None
    assert est.model.cfg.MODEL.DECODER.CONDITION_TYPE == "cliff"
    S = est.input_size[0]
    assert S == 320, f"Expected FAH-S 320x320, got {S}"
    net = mod.pose_net(est, heads=True, parts=False).float().eval()
    image = torch.rand(1,3,S,S)
    ray = torch.tensor([[.002,-.32,.002,-.32]], dtype=torch.float32)
    cond = torch.tensor([[0.,0.,.64]], dtype=torch.float32)
    with torch.no_grad():
        net(image,ray,cond)
    idx = [net.outs.index(k) for k in ("pt_xyz","pt_uv")]
    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net
        def forward(self,img,ray,cond):
            r = self.net(img,ray,cond)
            # Upstream layout: first 21 points are OpenPose-ordered joints.
            return r[idx[0]][:,:21,:], r[idx[1]][:,:21,:]
    wrapper = Wrapper().eval()
    inputs = (image,ray,cond)
    with torch.no_grad():
        j,uv = wrapper(*inputs)
    assert j.shape == (1,21,3) and uv.shape == (1,21,2)
    out = a.out.resolve()
    out.parent.mkdir(parents=True,exist_ok=True)
    torch.onnx.export(wrapper,inputs,str(out),input_names=["img","ray","cond"],
                      output_names=["joints","uv"],opset_version=19,dynamo=False,
                      external_data=False)
    import onnx
    import onnxruntime as ort
    onnx.checker.check_model(str(out))
    sess = ort.InferenceSession(str(out),providers=["CPUExecutionProvider"])
    for x,r,c in [inputs,(torch.rand_like(image),ray*1.1,cond+.03)]:
        with torch.no_grad():
            ref = wrapper(x,r,c)
        got = sess.run(["joints","uv"],{"img":x.numpy(),"ray":r.numpy(),"cond":c.numpy()})
        for key,expected,actual in zip(["joints","uv"],ref,got):
            np.testing.assert_allclose(actual,expected.numpy(),atol=3e-4,rtol=3e-3,err_msg=key)
    print("Exported and checked PyTorch/ONNX parity:",out)
    print("Note: this checks the exported direct head, not the full FAH video pipeline or Android speed.")

if __name__ == "__main__":
    main()
