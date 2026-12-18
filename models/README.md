# Model weights

Place the selected trained checkpoint here as `best.pt`.

Large `.pt` files are tracked with Git LFS. Install Git LFS before adding the model:

```bash
git lfs install
git lfs track "*.pt"
```

Confirm that the checkpoint is actually tracked by Git LFS before pushing.

## Optional YOLOP lane markings

Clone [hustvl/YOLOP](https://github.com/hustvl/YOLOP), install its requirements
in a separate environment with `torch.jit.trace` (e.g. PyTorch 2.5.1) and put
the official `End-to-end.pth` in `weights/`.
From the YOLOP repository root, run this Python code with the trusted checkpoint:

```python
import torch
from lib.config import cfg
from lib.models import get_net

class LaneOnly(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = get_net(cfg)

    def forward(self, x):
        return self.net(x)[2]

model = LaneOnly()
checkpoint = torch.load('weights/End-to-end.pth', map_location='cpu')
model.net.load_state_dict(checkpoint['state_dict'])
model.eval()
x = torch.zeros(1, 3, 384, 640)
with torch.no_grad():
    model(x)
    traced = torch.jit.trace(model, x)
    traced.save('yolop.torchscript')
```

Copy `yolop.torchscript` to `RoadLens/models/`. `load_lane_model()` uses only
this local file on CPU. It letterboxes OpenCV BGR frames, normalizes RGB with
ImageNet statistics and reads the two sigmoid channels (background, lane).
TorchScript is deprecated; on PyTorch 2.16 the loader relies on a private API.

The returned callable reports `(continuity, contrast)` in [0, 1]: lower-half
row coverage and median marking brightness above nearby pavement divided by 255.
Missing weights, sparse or ambiguous markings and weak contrast yield `None`
(unassessed). These are uncalibrated frame estimates. Dashed lines, occlusion,
glare and shadows can change both scores without any change in paint condition.
