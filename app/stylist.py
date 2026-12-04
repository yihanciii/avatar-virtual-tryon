"""AI stylist: an LLM turns a free-text request into one top, and a fast diffusion model draws it."""
import torch
from diffusers import AutoPipelineForText2Image
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.tryon_model import fit_garment

LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
GARMENT_MODEL = "stabilityai/sd-turbo"

SYSTEM_PROMPT = ("You are a fashion stylist. Suggest one top (shirt, blouse, t-shirt or sweater) for the request. "
                 "Reply in exactly two lines:\nGarment: a short product description, under 12 words\n"
                 "Tip: one styling tip")
# one worked example: a 0.5B model follows the format far more reliably with it (few-shot prompting)
EXAMPLE = [{"role": "user", "content": "something for a beach party"},
           {"role": "assistant", "content": "Garment: white linen short-sleeve shirt with a relaxed fit\n"
                                            "Tip: wear it open over a tank top with light shorts"}]
GARMENT_PROMPT = ("e-commerce product photo of one {}, the whole garment laid flat with collar, sleeves "
                  "and hem visible, centered, plain white background")


def parse_reply(text, request=""):
    fields = {}
    for line in text.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip(" *#-").lower()] = value.strip(" *")  # the LLM sometimes adds markdown
    # if the format was ignored, fall back to the first sentence
    garment = fields.get("garment") or " ".join(text.split(".")[0].split()[:12]) or request
    return {"garment": garment, "tip": fields.get("tip", "")}


class Stylist:
    def __init__(self, device="cpu"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
        self.llm = AutoModelForCausalLM.from_pretrained(LLM_MODEL).to(device).eval()

    @torch.no_grad()
    def suggest(self, request):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + EXAMPLE + [{"role": "user", "content": request}]
        inputs = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True,
                                                    return_tensors="pt").to(self.device)
        output = self.llm.generate(**inputs, max_new_tokens=80, do_sample=False)
        reply = self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return parse_reply(reply, request) | {"reply": reply}


class GarmentGenerator:
    """SD-Turbo needs only 1 to 4 denoising steps, so it also runs on CPU."""

    def __init__(self, device="cpu"):
        self.device = device
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.pipe = AutoPipelineForText2Image.from_pretrained(GARMENT_MODEL, torch_dtype=dtype).to(device)

    def __call__(self, description, seed=0, steps=2):
        generator = torch.Generator(self.device).manual_seed(seed)
        image = self.pipe(GARMENT_PROMPT.format(description), num_inference_steps=steps, guidance_scale=0.0,
                          generator=generator).images[0]
        return fit_garment(image)
