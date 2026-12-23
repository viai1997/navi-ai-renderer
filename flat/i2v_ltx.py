"""LTX-Video 2B distilled, image-to-video on CPU. usage: i2v_ltx.py first_frame.png "prompt" out.mp4 frames"""
import gc, sys, time, torch
from diffusers import LTXConditionPipeline, LTXVideoTransformer3DModel, AutoencoderKLLTXVideo
from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
from diffusers.utils import export_to_video, load_image
from huggingface_hub import hf_hub_download, list_repo_files
img, prompt, out, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); seed = int(sys.argv[5]) if len(sys.argv) > 5 else 7
fs = [f for f in list_repo_files("Lightricks/LTX-Video") if "2b" in f and "distilled" in f and "fp8" not in f and f.endswith(".safetensors")]; print(fs, flush=True)
ck = hf_hub_download("Lightricks/LTX-Video", sorted(fs)[-1])
B = "Lightricks/LTX-Video-0.9.5"
t = time.time()
p = LTXConditionPipeline.from_pretrained(B, transformer=None, vae=None, torch_dtype=torch.bfloat16)
with torch.no_grad(): e = p.encode_prompt(prompt, do_classifier_free_guidance=False, device="cpu")
pe, pm = e[0].float(), e[1]; del p; gc.collect(); print("text", round(time.time() - t), flush=True)
tr = LTXVideoTransformer3DModel.from_single_file(ck, config=B, subfolder="transformer", torch_dtype=torch.float32)
va = AutoencoderKLLTXVideo.from_single_file(ck, config=B, subfolder="vae", torch_dtype=torch.float32); va.enable_tiling()
p = LTXConditionPipeline.from_pretrained(B, transformer=tr, vae=va, text_encoder=None, tokenizer=None, torch_dtype=torch.float32)
from PIL import Image
w0, h0 = Image.open(img).size; WW, HH = (704, 704) if w0 == h0 else (480, 832)
t = time.time()
v = p(conditions=[LTXVideoCondition(image=load_image(img).resize((WW, HH)), frame_index=0)], prompt_embeds=pe, prompt_attention_mask=pm, width=WW, height=HH, num_frames=n,
      timesteps=[1000, 993, 987, 981, 975, 909, 725, 421], guidance_scale=1.0, decode_timestep=.05, decode_noise_scale=.025, image_cond_noise_scale=.025, generator=torch.Generator("cpu").manual_seed(seed)).frames[0]
print("video", round(time.time() - t), "s", flush=True); export_to_video(v, out, fps=24, quality=9)
