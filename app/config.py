"""Configuration for StreamDiffusion real-time demo."""

from typing import Dict, Literal, Optional
from pydantic import BaseModel
import os


class ModelConfig(BaseModel):
    """Configuration for a diffusion model."""

    id: str
    name: str = ""  # Short label for menus
    use_lcm_lora: bool = False
    description: str = ""
    pipeline_type: Literal[
        "streamdiffusion",
        "streamdiffusion-quantized",
        "diffusers",
        "flux",
        "flux-quantized",
        "flux-4bit",
        "monarchrt",
    ] = "streamdiffusion"
    lora_id: str = ""  # Optional LoRA to load
    num_inference_steps: int = 1  # For diffusers/flux pipeline
    guidance_scale: Optional[float] = None  # Per-model guidance scale
    width: Optional[int] = None  # Per-model output width (overrides config.width)
    height: Optional[int] = None  # Per-model output height (overrides config.height)
    # GPU memory it takes to load and run. None: unknown, so it gets the GPU to itself.
    vram_gb: Optional[float] = None
    # Quantization-specific fields
    base_model: str = ""  # For quantized models: the base model key
    quantized_path: str = ""  # Path to quantized weights
    use_ternary_linear: bool = True  # Convert BitLinear → TernaryLinear for speed (uses more VRAM)
    use_torch_compile: bool = False  # Use torch.compile for 1.2x speedup (slow first inference)
    # MonarchRT-specific fields
    monarchrt_mode: str = ""  # "causal" (Self-Forcing) or "bidirectional" (Wan2.1)
    monarchrt_config: str = ""  # Path to MonarchRT YAML config
    monarchrt_checkpoint: str = ""  # Path to MonarchRT checkpoint
    monarchrt_model_name: str = ""  # Wan model name (for bidirectional)
    num_output_frames: int = 21  # Default frame count for video generation
    is_text_to_video: bool = False  # True for text-to-video models (no input video required)


# Available model presets
MODELS: Dict[str, ModelConfig] = {
    "sd-turbo": ModelConfig(
        id="stabilityai/sd-turbo",
        name="SD-Turbo",
        use_lcm_lora=False,
        description="Fastest. Drives the live canvas and is the default for clips",
        pipeline_type="streamdiffusion",
        vram_gb=4,
    ),
    "sd15-lcm": ModelConfig(
        id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        name="SD 1.5 + LCM",
        use_lcm_lora=True,
        description="Stable Diffusion 1.5 with the LCM LoRA, four-step family",
        pipeline_type="streamdiffusion",
        vram_gb=4,
    ),
    "hyper-sdxl": ModelConfig(
        id="stabilityai/stable-diffusion-xl-base-1.0",
        name="Hyper-SDXL",
        use_lcm_lora=False,
        description="SDXL base with ByteDance's one-step LoRA",
        pipeline_type="diffusers",
        lora_id="ByteDance/Hyper-SD",
        num_inference_steps=1,
    ),
    "flux2-klein": ModelConfig(
        id="black-forest-labs/FLUX.2-klein-4B",
        name="FLUX.2 klein 4B",
        description="The best pictures for clips, seconds per frame. Needs 18 GB free",
        pipeline_type="flux",
        vram_gb=18,
        num_inference_steps=4,
        guidance_scale=1.0,
        width=512,
        height=512,
    ),
    # 1.58-bit Quantized Models (BitNet-style PTQ)
    "sd-turbo-1.58bit": ModelConfig(
        id="stabilityai/sd-turbo",
        name="SD-Turbo 1.58-bit",
        use_lcm_lora=False,
        description="Research only. The ternary U-Net produces noise",
        pipeline_type="streamdiffusion-quantized",
        base_model="sd-turbo",
        quantized_path="models/quantized/sd-turbo-1.58bit",
    ),
    "sd15-lcm-1.58bit": ModelConfig(
        id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        name="SD 1.5 + LCM 1.58-bit",
        use_lcm_lora=True,
        description="Research only. Rounding SD-Turbo the same way destroyed its pictures",
        pipeline_type="streamdiffusion-quantized",
        base_model="sd15-lcm",
        quantized_path="models/quantized/sd15-lcm-1.58bit",
    ),
    # FLUX Quantized Models
    "flux-klein-1.58bit": ModelConfig(
        id="black-forest-labs/FLUX.2-klein-4B",
        name="FLUX.2 klein 1.58-bit",
        description="Research only. Rounding SD-Turbo the same way destroyed its pictures",
        pipeline_type="flux-quantized",
        base_model="flux2-klein",
        quantized_path="models/quantized/flux-klein-1.58bit",
        num_inference_steps=4,
        guidance_scale=1.0,
        width=512,
        height=512,
    ),
    # FLUX 4-bit Quantization (for lower VRAM GPUs)
    "flux-klein-4bit": ModelConfig(
        id="black-forest-labs/FLUX.2-klein-4B",
        name="FLUX.2 klein 4-bit",
        description="The best pictures for clips, seconds per frame. Needs 7 GB free",
        pipeline_type="flux-4bit",
        vram_gb=7,
        num_inference_steps=4,
        guidance_scale=1.0,
        width=512,
        height=512,
    ),
    # MonarchRT Models (real-time video generation via Monarch attention DiT)
    "monarchrt-sf": ModelConfig(
        id="Infini-AI-Lab/MonarchRT",
        name="MonarchRT Self-Forcing",
        description="Autoregressive text-to-video",
        pipeline_type="monarchrt",
        monarchrt_mode="causal",
        monarchrt_config="MonarchRT/configs/self_forcing_monarch_dmd.yaml",
        monarchrt_checkpoint="MonarchRT/checkpoints/ode_init.pt",
        num_inference_steps=4,
        guidance_scale=3.0,
        width=832,
        height=480,
        num_output_frames=21,
        is_text_to_video=True,
    ),
    "monarchrt-wan": ModelConfig(
        id="Infini-AI-Lab/MonarchRT",
        name="MonarchRT Wan2.1",
        description="Bidirectional text-to-video, 50 steps",
        pipeline_type="monarchrt",
        monarchrt_mode="bidirectional",
        monarchrt_model_name="Wan2.1-T2V-1.3B",
        monarchrt_checkpoint="MonarchRT/checkpoints/Wan2.1-T2V-1.3B",
        num_inference_steps=50,
        guidance_scale=5.0,
        width=832,
        height=480,
        num_output_frames=81,
        is_text_to_video=True,
    ),
}

DEFAULT_MODEL = "sd-turbo"


class AppConfig(BaseModel):
    """Application configuration."""

    # Server settings
    host: str = "127.0.0.1"  # no authentication: bind loopback unless HOST says otherwise
    port: int = 7860
    reload: bool = False

    # Paths
    videos_dir: str = "videos"
    outputs_dir: str = "outputs"
    uploads_dir: str = "uploads"
    engines_dir: str = "engines"

    # Pipeline settings
    width: int = 512
    height: int = 512
    # TensorRT is opt-in: it needs extra packages and cannot run the live canvas.
    acceleration: Literal["none", "xformers", "tensorrt"] = "xformers"
    use_tiny_vae: bool = True

    # Debug
    debug: bool = False


# Load config from environment or use defaults
config = AppConfig(
    host=os.getenv("HOST", "127.0.0.1"),
    port=int(os.getenv("PORT", "7860")),
    videos_dir=os.getenv("VIDEOS_DIR", "videos"),
    engines_dir=os.getenv("ENGINES_DIR", "engines"),
    acceleration=os.getenv("ACCELERATION", "xformers").lower(),
    debug=os.getenv("DEBUG", "").lower() == "true",
)


# Default prompts
DEFAULT_PROMPT = "masterpiece, best quality, highly detailed"
DEFAULT_NEGATIVE_PROMPT = "blurry, low quality, distorted"


class PromptPreset(BaseModel):
    """A preset prompt with name and description."""

    prompt: str
    description: str


# Preset prompts for different styles
PROMPT_PRESETS: Dict[str, PromptPreset] = {
    "anime-ghibli": PromptPreset(
        prompt="anime style, studio ghibli inspired, soft colors, whimsical, magical atmosphere, hand-drawn, beautiful scenery, masterpiece",
        description="Anime - Studio Ghibli",
    ),
    "anime-cyberpunk": PromptPreset(
        prompt="anime cyberpunk style, neon lights, futuristic city, makoto shinkai inspired, vibrant colors, detailed, cinematic lighting",
        description="Anime - Cyberpunk",
    ),
    "cyberpunk-neon": PromptPreset(
        prompt="cyberpunk neon city, futuristic, rain, neon lights reflecting on wet streets, high tech, vibrant colors, highly detailed",
        description="Cyberpunk Neon City",
    ),
    "oil-painting": PromptPreset(
        prompt="oil painting style, classical art, rich colors, visible brushstrokes, dramatic lighting, renaissance inspired, masterpiece",
        description="Oil Painting - Classical",
    ),
    "watercolor": PromptPreset(
        prompt="watercolor painting, soft edges, flowing colors, artistic, delicate, paper texture, impressionist style, beautiful",
        description="Watercolor Painting",
    ),
    "fantasy": PromptPreset(
        prompt="fantasy art style, magical, ethereal lighting, intricate details, epic, mystical atmosphere, trending on artstation",
        description="Fantasy Art",
    ),
    "dark-gothic": PromptPreset(
        prompt="dark gothic style, dramatic shadows, moody atmosphere, dark fantasy, cinematic, muted colors, haunting, detailed",
        description="Dark Gothic",
    ),
    "comic-pop": PromptPreset(
        prompt="comic book style, pop art, bold colors, thick outlines, halftone dots, dynamic, vibrant, graphic novel aesthetic",
        description="Comic / Pop Art",
    ),
    "photorealistic": PromptPreset(
        prompt="photorealistic, ultra detailed, 8k, professional photography, sharp focus, natural lighting, hyperrealistic",
        description="Photorealistic",
    ),
    "impressionist": PromptPreset(
        prompt="impressionist painting style, visible brushstrokes, light and color, monet inspired, dreamy, soft focus, artistic",
        description="Impressionist",
    ),
    "pixel-art": PromptPreset(
        prompt="pixel art style, 16-bit, retro gaming aesthetic, vibrant colors, clean pixels, nostalgic, detailed sprites",
        description="Pixel Art / Retro",
    ),
    "sketch": PromptPreset(
        prompt="pencil sketch, hand-drawn, detailed linework, crosshatching, artistic, monochrome, professional illustration",
        description="Pencil Sketch",
    ),
}

DEFAULT_PRESET = "cyberpunk-neon"


class Medium(BaseModel):
    """What the canvas is redrawn in.

    A few-step model at moderate strength keeps the colours it is given and
    barely listens to words about technique. So a medium also prepares the paper:
    it shifts the input's tone and gives it a grain of the right coarseness
    before the model sees it.
    """

    name: str
    lead: str
    finish: str
    emphasis: float = 1.0  # Pushes the text embedding away from the bare subject
    saturation: float = 1.0
    exposure: float = 1.0
    contrast: float = 1.0
    grain_size: int = 1  # Pixels per grain

    def describe(self, subject: str) -> str:
        return f"{self.lead} of {subject}, {self.finish}"


MEDIUMS: Dict[str, Medium] = {
    "photo": Medium(
        name="Photograph",
        lead="photograph",
        finish="natural light, 35mm film",
        emphasis=1.2,
        contrast=1.05,
    ),
    "oil": Medium(
        name="Oil",
        lead="oil painting",
        finish="thick visible brushstrokes, impasto",
        emphasis=1.4,
        saturation=1.05,
        grain_size=4,
    ),
    "watercolour": Medium(
        name="Watercolour",
        lead="loose watercolour painting",
        finish="white paper, wet washes, bleeding edges",
        emphasis=1.4,
        saturation=0.85,
        exposure=1.1,
        grain_size=2,
    ),
    "anime": Medium(
        name="Anime film",
        lead="anime film background painting",
        finish="gouache, lush detail",
        emphasis=1.25,
        saturation=1.15,
    ),
    "woodblock": Medium(
        name="Woodblock",
        lead="ukiyo-e woodblock print",
        finish="flat ink colours, black outlines",
        emphasis=1.4,
        saturation=0.75,
    ),
    "pencil": Medium(
        name="Pencil",
        lead="graphite pencil sketch",
        finish="black and white, crosshatching on white paper",
        emphasis=1.4,
        saturation=0,
        exposure=1.15,
        contrast=0.85,
    ),
    "clay": Medium(
        name="Clay",
        lead="claymation miniature",
        finish="handmade plasticine, soft studio light",
        emphasis=1.4,
        grain_size=3,
    ),
    "neon": Medium(
        name="Neon night",
        lead="night photograph",
        finish="neon lights, rain, cinematic film still",
        emphasis=1.2,
        exposure=0.42,
        saturation=1.4,
        contrast=1.15,
    ),
}
