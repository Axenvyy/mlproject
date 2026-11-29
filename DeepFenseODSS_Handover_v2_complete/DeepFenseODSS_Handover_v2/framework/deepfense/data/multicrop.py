import torch

from deepfense.data.transforms.transforms import pad_combined


def multicrop_window(config):
    transforms = config.get("base_transform")
    if (
        config.get("dataset_type") != "StandardDataset"
        or config.get("shuffle", False)
        or config.get("distributed", False)
        or config.get("resume_enabled", False)
        or config.get("augment_transform")
        or config.get("mono", True) is not True
        or config.get("max_len") is not None
        or not isinstance(transforms, list)
        or len(transforms) != 1
        or not isinstance(transforms[0], dict)
        or set(transforms[0]) - {"type", "max_len", "random_pad", "pad_type"}
        or transforms[0].get("type") != "pad"
        or transforms[0].get("random_pad", False)
        or transforms[0].get("pad_type", "repeat") != "repeat"
    ):
        raise ValueError("Multi-crop requires an unshuffled mono StandardDataset with only deterministic repeat padding.")
    max_len = transforms[0].get("max_len", 64000)
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("Multi-crop padding max_len must be a positive integer.")
    return max_len


def validate_multicrop_model(model):
    losses = getattr(model, "losses", ())
    if (
        getattr(model, "main_loss_type", None) != "CrossEntropy"
        or len(losses) != 1
        or getattr(losses[0], "num_classes", None) != 2
        or getattr(losses[0], "bonafide_label", None) != 1
    ):
        raise ValueError("Multi-crop requires a single binary CrossEntropy loss with bonafide label 1.")


def split_crops(audio, max_len):
    if audio.ndim != 1 or len(audio) == 0:
        raise ValueError("Multi-crop requires nonempty mono audio.")
    if len(audio) <= max_len:
        first = torch.from_numpy(pad_combined(audio.numpy(), max_len))
        return first, torch.empty((0, max_len), dtype=audio.dtype)
    last = len(audio) - max_len
    return audio[:max_len], torch.stack(
        (audio[last // 2:last // 2 + max_len], audio[last:])
    )


def aggregate_crop_logits(model, outputs, batch, device):
    logits = outputs["logits"]
    extra_crops = batch["extra_crops"]
    owners = batch["crop_owner"].to(device)
    sums = logits.clone()
    counts = torch.ones(len(logits), dtype=logits.dtype, device=logits.device)
    for start in range(0, len(extra_crops), len(logits)):
        crops = extra_crops[start:start + len(logits)].to(device)
        mask = torch.ones_like(crops, dtype=torch.float32)
        crop_logits = model(crops, mask=mask)["logits"]
        crop_owners = owners[start:start + len(logits)]
        sums.index_add_(0, crop_owners, crop_logits)
        counts.index_add_(0, crop_owners, torch.ones_like(crop_owners, dtype=logits.dtype))
    combined = sums / counts.unsqueeze(1)
    outputs = dict(outputs)
    outputs["logits"] = combined
    outputs["scores"] = combined[:, 1] - combined[:, 0]
    outputs["probs"] = torch.sigmoid(outputs["scores"])
    return outputs
