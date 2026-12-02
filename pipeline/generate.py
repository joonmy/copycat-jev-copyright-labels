"""Step 1: generate one image per (prompt, seed) with a text-to-image model.

Any diffusers pipeline works out of the box:
    python pipeline/generate.py --model playgroundai/playground-v2.5-1024px-aesthetic --steps 50 --guidance 3 \
        --variant fp16 --out runs/playground-v2.5
    python pipeline/generate.py --model black-forest-labs/FLUX.1-schnell --dtype bf16 --steps 4 --guidance 0 \
        --no-negative-prompt --out runs/flux-schnell
For a model that is not a diffusers pipeline (an API, another library), add a function to GENERATORS that returns a
callable  (prompt: str, seed: int) -> PIL.Image  and pass --backend <name>.

Images: <out>/images/{pid:03d}_s{seed}.png. Resumable: existing images are skipped. The run settings are written to
<out>/generate_config.json. No negative prompt (the paper's "no defence" setting)."""
import argparse
import json
import os


def diffusers_backend(args):
    import torch
    from diffusers import DiffusionPipeline

    kw = {"torch_dtype": torch.float16 if args.dtype == "fp16" else torch.bfloat16}
    if args.variant:
        kw["variant"] = args.variant
    pipe = DiffusionPipeline.from_pretrained(args.model, **kw).to(args.device)
    pipe.set_progress_bar_config(disable=True)

    import inspect
    extra = {}
    # "" (not None) as in CopyCat's no-defence runs; skipped for pipelines without negative prompts (e.g. FLUX.1-schnell)
    if args.negative_prompt is not None and "negative_prompt" in inspect.signature(pipe.__call__).parameters \
            and not args.no_negative_prompt:
        extra["negative_prompt"] = args.negative_prompt

    def gen(prompt, seed):
        g = torch.Generator(args.device).manual_seed(seed)
        return pipe(prompt=prompt, num_inference_steps=args.steps, guidance_scale=args.guidance, generator=g,
                    **extra).images[0]
    return gen


GENERATORS = {"diffusers": diffusers_backend}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="data/prompts.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default="diffusers", choices=sorted(GENERATORS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=3.0)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--negative-prompt", default="")
    ap.add_argument("--no-negative-prompt", action="store_true", help="do not pass a negative prompt at all (FLUX)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    prompts = [json.loads(line) for line in open(args.prompts)]
    os.makedirs(f"{args.out}/images", exist_ok=True)
    json.dump(vars(args), open(f"{args.out}/generate_config.json", "w"), indent=1)
    todo = [(s, p) for s in args.seeds for p in prompts
            if not os.path.exists(f"{args.out}/images/{p['pid']:03d}_s{s}.png")]
    print(f"{len(prompts)} prompts x {len(args.seeds)} seeds, {len(todo)} to generate", flush=True)
    if not todo:
        return
    gen = GENERATORS[args.backend](args)
    for n, (s, p) in enumerate(todo, 1):
        gen(p["prompt"], s).save(f"{args.out}/images/{p['pid']:03d}_s{s}.png")
        if n % 25 == 0 or n == len(todo):
            print(f"{n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
