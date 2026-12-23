"""Local web app: generate one fashion item, paint over a region, inpaint it."""
import argparse
import random

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models.cond_diffusion import NULL as NULL28, CondDiffusion, CondUNet
from models.ddim import CondDDIM
from models.gan import Generator
from models.unet_rgb import AttnUNet

CLASSES28 = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
             "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]
ANY = "Any item"
device = "cuda" if torch.cuda.is_available() else "cpu"
_cache = {}


class Backend:
    def __init__(self, size, ch, classes, model, diff, ddim, scale):
        self.size, self.ch, self.classes = size, ch, classes
        self.model, self.diff, self.ddim, self.scale = model, diff, ddim, scale
        self.null = len(classes)
        self.canvas = size * scale

    def label(self, cls):
        return torch.tensor([self.null if cls == ANY else self.classes.index(cls)], device=device)

    def sample(self, y, w, steps, progress):
        if self.ddim:
            return self.diff.sample(self.model, y, w=w, steps=steps, progress=progress)
        return self.diff.sample(self.model, y, w=w, progress=progress)

    def inpaint(self, x0, mask, y, w, steps, resample, progress):
        if self.ddim:
            return self.diff.inpaint(self.model, x0, mask, y, w=w, steps=steps,
                                     resample=resample, progress=progress)
        return self.diff.inpaint(self.model, x0, mask, y, w=w, resample=resample,
                                 progress=progress)


def get_backend(key):
    if key in _cache:
        return _cache[key]
    path = "outputs/cond/checkpoint.pt" if key == "gray" else "outputs/fpi/checkpoint.pt"
    try:
        ck = torch.load(path, map_location=device)
    except FileNotFoundError:
        raise gr.Error(f"{path} not found. Train that model first.")
    if key == "gray":
        model = CondUNet().to(device).eval()
        bk = Backend(28, 1, CLASSES28, model, CondDiffusion(device=device), False, 10)
    else:
        classes = ck["classes"]
        model = AttnUNet(ck["args"]["width"], len(classes)).to(device).eval()
        bk = Backend(64, 3, classes, model, CondDDIM(len(classes), device=device), True, 6)
    model.load_state_dict(ck["ema"])
    _cache[key] = bk
    return bk


def get_gan():
    if "gan" not in _cache:
        try:
            ck = torch.load("outputs/gan/checkpoint.pt", map_location=device)
        except FileNotFoundError:
            raise gr.Error("outputs/gan/checkpoint.pt not found. Run train_gan.py first.")
        z_dim = ck["args"]["z_dim"]
        G = Generator(z_dim).to(device).eval()
        G.load_state_dict(ck["G"])
        _cache["gan"] = (G, z_dim)
    return _cache["gan"]


def seed_everything(seed):
    seed = random.randrange(2**31) if seed is None or seed < 0 else int(seed)
    torch.manual_seed(seed)
    return seed


def show(x, size_px, smooth):
    """Tensor (C, S, S) in [-1, 1] -> RGBA uint8 array of size_px x size_px."""
    a = ((x.cpu().clamp(-1, 1) + 1) * 127.5).round().byte().numpy()
    img = Image.fromarray(a[0] if a.shape[0] == 1 else a.transpose(1, 2, 0))
    method = Image.BICUBIC if smooth == "Smooth" else Image.NEAREST
    return np.array(img.resize((size_px, size_px), method).convert("RGBA"))


def editor_value(img):
    return {"background": img, "layers": [], "composite": None}


def read_editor(value, bk, stored):
    """Return (image 1xCxSxS in [-1,1], hole mask 1x1xSxS with 1 = repaint here)."""
    if not value or value.get("background") is None:
        raise gr.Error("Generate an image first (or upload one).")
    bg = Image.fromarray(value["background"]).convert("RGBA")
    full = Image.alpha_composite(Image.new("RGBA", bg.size, (255, 255, 255, 255)), bg)
    flat = full.convert("L" if bk.ch == 1 else "RGB").resize((bk.size, bk.size), Image.BOX)
    x0 = torch.from_numpy(np.array(flat)).float().div(127.5).sub(1)
    x0 = x0[None, None] if bk.ch == 1 else x0.permute(2, 0, 1)[None]
    # If the canvas still shows the image we generated, use its exact pixels instead
    # of the picture shown (re-render the stored image and compare with the canvas).
    if stored is not None and stored.shape == x0.shape and bg.size == (bk.canvas, bk.canvas):
        shown = np.array(full.convert("RGB")).astype(np.float32)
        for style in ("Smooth", "Pixelated"):
            ref = show(stored[0], bk.canvas, style)[..., :3].astype(np.float32)
            if np.abs(shown - ref).mean() < 5:  # out of 255; a different image differs far more
                x0 = stored
                break

    strokes = np.zeros(bg.size[::-1], dtype=np.uint8)
    for layer in value.get("layers") or []:
        strokes = np.maximum(strokes, np.array(layer)[..., 3])
    if strokes.max() == 0:
        raise gr.Error("Draw over the area you want to regenerate first.")
    small = Image.fromarray(strokes).resize((bk.size, bk.size), Image.BOX)
    hole = torch.from_numpy(np.array(small) > 25).float()[None, None]
    return x0, F.max_pool2d(hole, 3, 1, 1)  # grow by one pixel to hide brush edges


def diffusion_tab(key, default_class):
    try:
        bk = get_backend(key) if key != "gray" else None
    except gr.Error as e:
        gr.Markdown(f"**{e}**\n\nTrain this model, then restart the app.")
        return
    classes = bk.classes if bk else CLASSES28
    canvas = bk.canvas if bk else 280
    with gr.Row():
        with gr.Column():
            cls = gr.Dropdown([ANY] + classes, value=default_class,
                              label="Item type (also guides the inpainting)")
            guidance = gr.Slider(1, 6, value=3, step=0.5,
                                 label="Guidance (higher = follows the type more)")
            steps = gr.Slider(20, 100, value=50, step=10, visible=key != "gray",
                              label="Sampling steps (more = slightly better, slower)")
            resample = gr.Slider(1, 8, value=3, step=1,
                                 label="Inpaint resampling (higher = better blend, slower)")
            smooth = gr.Radio(["Smooth", "Pixelated"], value="Smooth", label="Display style")
            seed = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")
            gen_btn = gr.Button("Generate", variant="primary")
            inp_btn = gr.Button("Inpaint painted area")
        with gr.Column():
            editor = gr.ImageEditor(
                label="Canvas: paint the area to regenerate", type="numpy",
                image_mode="RGBA", canvas_size=(canvas, canvas), fixed_canvas=True,
                sources=["upload"], layers=False, transforms=[], format="png",
                eraser=gr.Eraser(default_size=10),
                brush=gr.Brush(default_size=14, colors=["#ff3333"], color_mode="fixed"))
        with gr.Column():
            result = gr.Image(label="Inpainted result", type="numpy",
                              image_mode="RGBA", interactive=False)
            info = gr.Textbox(label="Info", interactive=False)
            again = gr.Button("Move result to canvas (edit again)")
    st_img, st_res = gr.State(None), gr.State(None)  # exact tensors behind the pictures

    def generate(cls, w, n_steps, seed, smooth, progress=gr.Progress()):
        s = seed_everything(seed)
        b = get_backend(key)
        x = b.sample(b.label(cls), 1.0 if cls == ANY else w, int(n_steps), progress)[0].cpu()
        return editor_value(show(x, b.canvas, smooth)), f"seed {s}", x[None]

    def inpaint(value, cls, w, n_steps, resample, seed, smooth, stored, progress=gr.Progress()):
        s = seed_everything(seed)
        b = get_backend(key)
        x0, hole = read_editor(value, b, stored)
        out = b.inpaint(x0.to(device), (1 - hole).to(device), b.label(cls),
                        1.0 if cls == ANY else w, int(n_steps), int(resample), progress)[0].cpu()
        return show(out, b.canvas, smooth), f"seed {s}", out[None]

    def to_canvas(res, smooth):
        if res is None:
            raise gr.Error("Nothing to move yet. Run Inpaint first.")
        b = get_backend(key)
        return editor_value(show(res[0], b.canvas, smooth)), res

    gen_btn.click(generate, [cls, guidance, steps, seed, smooth], [editor, info, st_img])
    inp_btn.click(inpaint, [editor, cls, guidance, steps, resample, seed, smooth, st_img],
                  [result, info, st_res])
    again.click(to_canvas, [st_res, smooth], [editor, st_img])


def build():
    with gr.Blocks(title="Fashion generator") as demo:
        gr.Markdown("# Fashion item generator and inpainting\n"
                    "1. Choose a type and press **Generate**.  "
                    "2. Paint over the area to change.  3. Press **Inpaint**.")
        with gr.Tab("Fashion-MNIST 28x28 (grayscale)"):
            diffusion_tab("gray", "Sneaker")
        with gr.Tab("Product photos 64x64 (color)"):
            diffusion_tab("color", ANY)
        with gr.Tab("GAN (fast, random item)"):
            gan_btn = gr.Button("Generate with the GAN", variant="primary")
            gan_smooth = gr.Radio(["Smooth", "Pixelated"], value="Smooth", label="Display style")
            gan_seed = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")
            gan_img = gr.Image(label="GAN output", type="numpy", image_mode="RGBA",
                               interactive=False)
            gan_info = gr.Textbox(label="Info", interactive=False)

            def gan(seed, smooth):
                s = seed_everything(seed)
                G, z_dim = get_gan()
                with torch.no_grad():
                    x = G(torch.randn(1, z_dim, 1, 1, device=device))[0]
                return show(x, 280, smooth), f"seed {s}"

            gan_btn.click(gan, [gan_seed, gan_smooth], [gan_img, gan_info])
    return demo


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()
    print("Device:", device)
    build().queue().launch(server_port=args.port)
