"""Validate real-chip teacher-to-student regression on the GPU without writing results."""
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf

from biomassters_kd import DATA, PANGAEA, SPECS, TEACHERS, Student, View, configurations, fix_seed, preprocessor, student_bands


def main():
    fix_seed(234); cfg = configurations(); raw = instantiate(cfg, split="train")
    view = View(raw, preprocessor(cfg, student_bands(cfg)), [0, 1])
    images = torch.stack([view[i][0] for i in range(2)]).cuda()
    targets = torch.stack([view[i][1] for i in range(2)]).cuda()
    student = Student(len(student_bands(cfg))).cuda().train()
    assert images.shape == (2, 10, 224, 224) and targets.shape == (2, 256, 256)
    pred = student(images); loss = F.mse_loss(pred, targets); loss.backward()
    assert pred.shape == targets.shape and torch.isfinite(loss) and any(p.grad is not None for p in student.encoder.parameters())
    print(f"Supervised real-chip smoke passed: MSE {loss.item():.2f}", flush=True)
    for name in SPECS:
        encoder_name, _, _, bands = SPECS[name]
        e = OmegaConf.load(PANGAEA / "configs/encoder" / (encoder_name + ".yaml")); e.input_bands = {"optical": bands}
        model = instantiate(OmegaConf.load(PANGAEA / "configs/decoder/reg_upernet.yaml"), encoder=instantiate(e), finetune=True)
        checkpoints = list((TEACHERS / name).rglob("checkpoint__best.pth"))
        if len(checkpoints) != 1: raise ValueError(f"Expected one checkpoint for {name}")
        ckpt = torch.load(checkpoints[0], map_location="cpu", weights_only=False, mmap=True)
        model.load_state_dict(ckpt["model"], strict=True); del ckpt
        model = model.cuda().eval()
        teacher_view = View(raw, preprocessor(cfg, bands), [0, 1])
        teacher_images = torch.stack([teacher_view[i][0] for i in range(2)]).cuda()
        teacher_targets = torch.stack([teacher_view[i][1] for i in range(2)]).cuda()
        torch.testing.assert_close(teacher_targets, targets)
        with torch.inference_mode():
            teacher_pred = model({"optical": teacher_images.unsqueeze(2)}, output_shape=(256, 256))[:, 0]
        student.zero_grad(set_to_none=True)
        student_pred = student(images); loss = F.mse_loss(student_pred, teacher_pred.detach().clone()); loss.backward()
        assert teacher_pred.shape == targets.shape and torch.isfinite(loss) and torch.isfinite(teacher_pred).all()
        print(f"{name} teacher-to-student smoke passed: teacher MSE {F.mse_loss(teacher_pred, targets).item():.2f}; KD MSE {loss.item():.2f}", flush=True)
        del model, teacher_images, teacher_targets, teacher_pred
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
