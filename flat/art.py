"""Flat-vector art pieces with an open model on a CPU runner (no account, no key).
SDXL base 1.0 + SDXL-Lightning 4-step UNet (both CreativeML OpenRAIL++-M), background removed with rembg/ISNet.
usage: art.py job.json shard n_shards out_dir"""
import gc, json, os, sys, time
import torch
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel, EulerDiscreteScheduler, AutoencoderKL
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from rembg import remove, new_session

job, shard, n, out = json.load(open(sys.argv[1])), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
os.makedirs(out, exist_ok=True)
STYLE = ("flat vector illustration of {p}, clean bold shapes, thin dark outline, soft two-tone cel shading, "
         "muted natural colours, educational nature infographic, isolated on a plain solid white background, "
         "centered, nothing else in the picture, no text, no ground, no shadow")
SCENE = ("flat vector illustration, {p}, clean bold shapes, thin dark outlines, soft two-tone cel shading, rich warm colours, "
         "polished 2D animation film still, vertical composition, no text, no watermark")
W, H = job.get("art_size", [1024, 1024]); scene = job.get("scenes", False)
todo = [(a["id"], s, (job.get('style') or (SCENE if scene else STYLE)).format(p=a["prompt"])) for a in job["art"] for s in a["seeds"]][shard::n]
B = "stabilityai/stable-diffusion-xl-base-1.0"
T = torch.float32
pipe = StableDiffusionXLPipeline.from_pretrained(B, unet=None, vae=None, torch_dtype=T, variant="fp16", use_safetensors=True)
emb = {}
with torch.no_grad():
    for _, _, p in todo:
        if p not in emb:
            e = pipe.encode_prompt(p, device="cpu", num_images_per_prompt=1, do_classifier_free_guidance=False)
            emb[p] = (e[0], e[2])
del pipe; gc.collect()
unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(B, subfolder="unet")).to(T)
unet.load_state_dict(load_file(hf_hub_download("ByteDance/SDXL-Lightning", "sdxl_lightning_4step_unet.safetensors")))
gc.collect()
vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=T)
vae.enable_slicing()
sch = EulerDiscreteScheduler.from_config(EulerDiscreteScheduler.load_config(B, subfolder="scheduler"), timestep_spacing="trailing")
pipe = StableDiffusionXLPipeline(vae=vae, unet=unet, scheduler=sch, text_encoder=None, text_encoder_2=None,
                                 tokenizer=None, tokenizer_2=None)
ses = new_session("isnet-general-use")
for aid, seed, p in todo:
    t = time.time()
    im = pipe(prompt_embeds=emb[p][0], pooled_prompt_embeds=emb[p][1], num_inference_steps=4, guidance_scale=0,
              width=W, height=H, generator=torch.Generator("cpu").manual_seed(seed)).images[0]
    im.convert("RGB").save(f"{out}/{aid}-{seed}.jpg", quality=95)
    if scene:
        print(aid, seed, f"{time.time() - t:.0f}s", flush=True); continue
    cut = remove(im, session=ses)
    bb = cut.getbbox()
    (cut.crop(bb) if bb else cut).save(f"{out}/{aid}-{seed}.png")
    print(aid, seed, f"{time.time() - t:.0f}s", bb, flush=True)
