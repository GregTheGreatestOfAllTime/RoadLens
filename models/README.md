# Model weights

Place the selected trained checkpoint here as `best.pt`.

Large `.pt` files are tracked with Git LFS. Install Git LFS before adding the model:

```bash
git lfs install
git lfs track "*.pt"
```

Confirm that the checkpoint is actually tracked by Git LFS before pushing.

The optional Stage 6 Retinexformer checkpoints are separate from these YOLO
models. Download instructions, pinned revisions, verified hashes, and the
disabled-by-default integration are documented in
[`docs/retinexformer.md`](../docs/retinexformer.md). Enhancement `.pth` files
under `models/retinexformer/` are intentionally ignored by Git.
