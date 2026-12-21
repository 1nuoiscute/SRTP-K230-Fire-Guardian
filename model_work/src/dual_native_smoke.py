"""Independent native1 ONNX inference for one image. No actuator or alarm output."""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
from PIL import Image
from rect384_tools_20261220 import preprocess_board_top_rect, decode_fire_boxes


def open_head(path, role):
    import onnxruntime as ort
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=opt, providers=["CPUExecutionProvider"])
    names = ast.literal_eval(session.get_modelmeta().custom_metadata_map.get("names", "{}"))
    if names != {0: role}:
        raise ValueError(f"expected {role}, got {names}")
    inp, = session.get_inputs()
    out, = session.get_outputs()
    if (inp.shape != [1,3,384,640] or out.shape != [1,5,5040]
            or inp.type != "tensor(float)" or out.type != "tensor(float)"):
        raise ValueError(f"wrong native1 ONNX contract for {role}")
    return lambda x: session.run([out.name], {inp.name: x})[0]


class DualNative:
    def __init__(self, fire, smoke):
        self.heads = {"fire": open_head(fire, "fire"), "smoke": open_head(smoke, "smoke")}

    def predict(self, image):
        x, meta = preprocess_board_top_rect(image)
        x = x.astype(np.float32) / 255.
        # Never suppress a smoke box just because a flame occupies the same area.
        return {name: decode_fire_boxes(run(x), meta, conf_thres=.25, iou_thres=.6, fire_channel=4)
                for name, run in self.heads.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fire", "smoke", "image"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        print(json.dumps(DualNative(args.fire, args.smoke).predict(image), indent=2))
