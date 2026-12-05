"""Process-wide Conv3d patch-embedding fix, applied at interpreter start-up.

    PYTHONPATH=/path/to/Iris/scripts/conv3d_patch qev serve --model OmniJev/OneJev-4B --port 8000

Python imports `sitecustomize` automatically from PYTHONPATH in every process (uvicorn workers,
DataLoader workers, subprocesses), so the patch reaches wherever the model actually runs.
Set IRIS_CONV3D_PATCH=0 to disable.
"""
import os
import sys

if os.environ.get("IRIS_CONV3D_PATCH", "1") != "0":
    try:
        import torch
        import torch.nn.functional as F
        from torch import nn

        _original = nn.Conv3d.forward


        def _forward(self, x):
            kt, kh, kw = self.kernel_size
            if (tuple(self.kernel_size) != tuple(self.stride) or self.padding != (0, 0, 0)
                    or self.dilation != (1, 1, 1) or self.groups != 1 or x.ndim != 5):
                return _original(self, x)
            n, c, t, h, w = x.shape
            if t % kt or h % kh or w % kw:
                return _original(self, x)
            patches = (x.view(n, c, t // kt, kt, h // kh, kh, w // kw, kw)
                       .permute(0, 2, 4, 6, 1, 3, 5, 7)
                       .reshape(n, (t // kt) * (h // kh) * (w // kw), c * kt * kh * kw))
            weight = self.weight.reshape(self.out_channels, -1).to(patches.dtype)
            bias = self.bias.to(patches.dtype) if self.bias is not None else None
            out = F.linear(patches, weight, bias)  # [n, P, out]
            return out.permute(0, 2, 1).reshape(n, self.out_channels, t // kt, h // kh, w // kw)


        nn.Conv3d.forward = _forward


        sys.stderr.write("[iris] Conv3d kernel==stride forward replaced by matmul\n")
    except Exception as exc:  # torch missing or incompatible: leave the process alone
        sys.stderr.write(f"[iris] Conv3d patch not applied: {exc!r}\n")
