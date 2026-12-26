"""A batch of img2img runs: the combinations of some settings, made in one go and kept in rope, to compare side by
side. A template: copy it, fill in the three numbered parts, and run it from the repo root:

    .venv/bin/python run_img2img.py --list    # only print the batch, after checking every request
    .venv/bin/python run_img2img.py           # queue them all in rope-queue, which has to be running

Every result lands in a rope folder named after its combination, with its recipe. README.md, "From Python",
describes Request, run() and Submitted."""
import dataclasses
import itertools
import sys

import img2img

# 1. What every request shares: the inputs, the prompt and the fixed settings. Keep the seed fixed, so the images
#    differ only by the settings being compared.
BASE = img2img.Request(
    images=["photo.jpg"],
    prompt="",  # the edit, for every combination; a LoRA's trigger (TRIGGERS) is added where the LoRA is in
    count=1,  # images per combination, one seed each from `seed`
    seed=42,
    into="tests/skin",  # the prefix of the rope folders: into_model_loras, see folder()
    resolution=1024,  # 2.1 and 2.1-turbo scale the reference images to about this many pixels a side; 0 keeps their size.
    #                   2511 has no such setting, so batch() leaves it out of 2511's requests
    # the rest, with their defaults: negative="", steps=None, cfg=None, enhance=False, tags=[], note=None
)

# 2. The settings to vary: every model in LORAS, with every choice of its LoRAs, each one in or out, the empty
#    choice included (2 ** len(LoRAs) choices), and for 2511 every Lightning setting as well.
LORAS = {  # model -> its LoRAs, name[:strength] as on the command line (.safetensors implied); [] for plain only
    "2511": ["qwen-edit-skin-1.1", "Skin_Fix_rank64:0.7"],
    "2.1": [],
    "2.1-turbo": [],  # Qwen-Image-2.1-Turbo: 8 steps; delete the line to leave it out
}
LIGHTNING = ["4", "8"]  # 2511 only
TRIGGERS = {  # LoRA name (no strength, no .safetensors) -> the prompt its author asks for; added for that LoRA
    "qwen-edit-skin-1.1": "Make the subjects skin details more prominent and natural.",
}

# run()'s keyword arguments: fresh (compute again even when ComfyUI has an identical result cached) and library (the
# rope library; default $ROPE_LIBRARY, else ~/.local/share/rope).
OPTIONS = {"fresh": False}


def choices(items: list) -> list[tuple]:
    """Every way of picking some of `items`, from none to all of them."""
    return [c for k in range(len(items) + 1) for c in itertools.combinations(items, k)]


def lora_name(lora: str | tuple[str, float]) -> str:
    """A LoRA's name as TRIGGERS keys it: "Skin_Fix_rank64:0.8", "Skin_Fix_rank64.safetensors" and
    ("Skin_Fix_rank64", 0.8) are all "Skin_Fix_rank64"."""
    spec = lora if isinstance(lora, str) else lora[0]
    return spec.split(":")[0].removesuffix(".safetensors")


def folder(model: str, loras: tuple[str, ...]) -> str:
    """The rope folder of a combination: into_model_loras, e.g. tests/skin_2511_qwen-edit-skin-1.1+Skin_Fix_rank64:0.8;
    without a LoRA, into_model. BASE's own LoRAs are in every combination, so they are not in the name."""
    if not BASE.into:
        raise ValueError("BASE.into is needed: the folders are named from it")
    bits = [BASE.into, model]
    if loras:
        bits.append("+".join(l.replace(".safetensors", "") for l in loras))
    return "_".join(bits)


def prompt(loras: tuple[str, ...]) -> str:
    """BASE.prompt followed by the triggers of BASE's LoRAs and of `loras`, each trigger once."""
    triggers = dict.fromkeys(TRIGGERS.get(lora_name(l), "") for l in [*BASE.lora, *loras])
    return " ".join(p for p in [BASE.prompt, *triggers] if p)


def batch():
    """The requests, one per combination, each BASE with the combination's fields changed; BASE's LoRAs stay."""
    # 3. The grid.
    for model, loras_of_model in LORAS.items():
        resolution = BASE.resolution if model != "2511" else None  # 2511 rejects a resolution
        for lightning, loras in itertools.product(LIGHTNING if model == "2511" else [None], choices(loras_of_model)):
            yield dataclasses.replace(BASE, prompt=prompt(loras), model=model, lightning=lightning,
                                      resolution=resolution, lora=[*BASE.lora, *loras], into=folder(model, loras))


def main() -> None:
    requests = [r.settled() for r in batch()]  # a bad field is a ValueError here, before anything runs
    if "--list" in sys.argv[1:]:
        for n, r in enumerate(requests, start=1):
            setting = f"lightning {r.lightning}" if r.model == "2511" else f"resolution {r.resolution}"
            loras = ", ".join(f"{name}:{strength:g}" for name, strength in r.lora) or "none"
            print(f"#{n} {r.into}: model {r.model}, {setting}, {r.steps} steps, cfg {r.cfg:g}, seed {r.seed}, "
                  f"LoRA {loras}; prompt {r.prompt!r}")
        folders = dict.fromkeys(r.into for r in requests)
        print(f"{len(requests)} requests, {sum(r.count for r in requests)} images, {len(folders)} folders")
        return
    submitted = img2img.run(requests, **OPTIONS)
    queued = [s for s in submitted if s.group is not None]
    print()
    if queued:
        groups = [s.group for s in queued]
        print(f"{len(queued)} requests queued as groups {min(groups)}–{max(groups)}, {sum(s.count for s in queued)} images")
    if len(queued) < len(submitted):
        sys.exit(f"{len(submitted) - len(queued)} requests skipped; see above")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, img2img.Error) as e:
        sys.exit(f"error: {e}")
    except KeyboardInterrupt:
        sys.exit(130)
