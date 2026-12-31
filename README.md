# draw-realtime

Draw with flat shapes on the left. A diffusion model paints the picture on the right while you work. It runs on your own NVIDIA GPU, under Linux.

![The live canvas: a castle and a dragon are drawn from flat shapes while an oil painting of them appears next to it, then the same drawing in other media](docs/media/live.gif)

<sub>The app replaying a drawing, recorded in real time with SD-Turbo on an NVIDIA A10. The numbers above the render are the page's own. [The same as a video file](docs/media/live.mp4).</sub>

- **Draw, or point it at something.** Brush, scissors, shapes, fill, undo, and pressure from a pen. A camera, a clip or a shared screen can take the place of the drawing, and you can draw on top of it.
- **Eight media.** Photograph, oil, watercolour, anime film, woodblock, pencil, clay and neon night. Each one changes tone and texture as well as the prompt, so the choice shows.
- **One slider that matters.** Strength decides how far the model may move from your drawing.
- **Whole clips too.** The same media redraw a video file from the browser, the command line or the API. The result keeps its shape, frame rate and sound.

**[See it paint a rocket launch](https://jasperan.github.io/draw-realtime/)**, replayed in your browser. No GPU needed for that.

## Install

For the command line, install the PyPI package with [uv](https://docs.astral.sh/uv/):

```bash
uv tool install --python 3.12 jasperan-draw-realtime
draw-realtime --help
draw-realtime clip input.mp4 -p "a dog in a meadow" --medium oil
```

Clip rendering needs Linux, an NVIDIA GPU, `ffmpeg` and model weights, downloaded on first use. The package includes the Python engine and its vendored [StreamDiffusion](https://github.com/cumulo-autumn/StreamDiffusion) code, but not the browser UI, model weights or optional MonarchRT checkout.

### Browser app

You need Linux, an NVIDIA GPU, `ffmpeg`, [uv](https://docs.astral.sh/uv/) and Node.js 20.19 or newer. SD-Turbo uses about 3 GB of GPU memory.

```bash
git clone https://github.com/jasperan/draw-realtime.git
cd draw-realtime
./start.sh
```

Open <http://localhost:7860>. The first start installs the packages, builds the page and downloads about 2.5 GB of weights. The page opens before the model is ready and says what it is waiting for.

## Film

[![A Saturn V launch next to its live oil painting](docs/media/film.gif)](docs/media/film.mp4)

<sub>Fifty-eight seconds, with music. Every painting in it came out of this app's engine. Launch footage: NASA.</sub>

## Draw

![The whole app: drawing tools on the left, your drawing and its render side by side, and the words, media and sliders below](docs/media/app.webp)

Say what the drawing is, then draw it badly. Big flat shapes work better than outlines, because the model reads colour and position first.

| Control | What it does |
|---|---|
| Strength | Low keeps your shapes. High follows your words. 40 to 55 suits drawings, 35 to 50 suits video. |
| Paper grain | Noise added to your drawing before the model sees it. Flat colour gives the model nothing to work with, and grain does. |
| Passes | How many times the model goes over the picture. One is fastest, two is the default. |
| Variation | Another seed. The same drawing, words and seed always give the same picture. |
| Stacked | Lays your drawing over the render, for tracing. |

Your drawing, its settings and the pictures you keep are stored in the browser and survive a reload. The undo history does not.

The scissors cut a filled shape in one stroke. They are the quickest way to lay down a hill, a roof or a face.

<details>
<summary>Keyboard shortcuts</summary>

| Key | |
|---|---|
| B, C, R, O | Brush, cut a shape, rectangle, ellipse |
| F, E, I | Fill, eraser, pick a colour |
| [ and ] | Smaller and larger brush |
| K | Keep this picture |
| N | New variation |
| Ctrl Z, Ctrl Shift Z | Undo, redo |

</details>

## Redraw a clip

![Five frames of a retriever running through a meadow, then the same frames in oil, watercolour and pencil by SD-Turbo, and in oil by FLUX.2](docs/media/clip.webp)

Use the Clip page, or the command line:

```bash
uv run python cli.py dog.mp4 -p "a golden retriever running through a meadow" --medium oil
uv run python cli.py dog.mp4 -p "a golden retriever running through a meadow" --medium pencil --strength 0.35
uv run python cli.py dog.mp4 -p "a golden retriever running through a meadow" --medium oil -m flux-klein-4bit
```

The result keeps the clip's shape, frame rate and sound, at about 512 × 512 pixels' worth of area. A 16:9 clip comes out at 694 × 390.

Each frame is redrawn on its own from the same noise. That works best when the words describe what is in the clip. Ask for another animal and it may change its pose from one frame to the next. Woodblock and neon change the picture most, so give them less strength.

The Library page shows the words and settings behind each result, and can load them again.

**Five styles** renders one clip as oil, watercolour, impressionist, pop art and ukiyo-e with FLUX.2 klein, plus this grid. It uses the 4-bit weights when less than 18 GB is free.

![A golden retriever clip as an oil painting, a watercolour, an impressionist painting, pop art and a woodblock print, next to the original](docs/media/five-styles.webp)

```bash
uv run python cli.py multistyle dog.mp4 --description "a golden retriever running through a meadow"
```

Without a description it asks LLaVA through a local [Ollama](https://ollama.com). Run `ollama pull llava` first. If `llama3.2` is there too, it merges LLaVA's notes on five frames into one sentence.

## Models

| Model | Used for | GPU memory | State |
|---|---|---|---|
| SD-Turbo (default) | Live canvas, clips | 3 GB | Works |
| SD 1.5 + LCM | Live canvas, clips | 4 GB | Works |
| FLUX.2 klein 4B, 4-bit | Clips, five styles | 7 GB | Works. The best pictures, 4 to 9 seconds per frame |
| FLUX.2 klein 4B | Clips, five styles | 18 GB | Not run. The test GPU never had that much free |
| Hyper-SDXL | Clips | 9 GB | Works. Good faces, and the medium shows less |
| MonarchRT | Text to video | | Separate install, see below. Not tested since the last rewrite |
| 1.58-bit variants | Nothing useful | | [A failed experiment](#the-158-bit-experiment) |

`uv run python cli.py --list-models` says which ones can run on your machine, and why the others cannot.

### Text to video

The Text to video page and `cli.py generate` use [MonarchRT](https://github.com/Infini-AI-Lab/MonarchRT) with Wan2.1. It needs a newer PyTorch (2.8 or later) and flash-attn, so give it an environment of its own:

```bash
git clone https://github.com/Infini-AI-Lab/MonarchRT.git   # inside this folder, then follow its README
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B --local-dir MonarchRT/checkpoints/Wan2.1-T2V-1.3B
python cli.py generate "a golden retriever running through a sunlit meadow" -m monarchrt-wan --frames 21
```

[A sample from an earlier version](docs/samples/monarchrt_sample.mp4) is in the repo.

## Speed

Time from sending a 512 × 512 drawing to having its picture back, over the WebSocket the page uses:

| Passes | Median, free GPU | Median, busy GPU |
|---:|---:|---:|
| 1 | 86 ms | 196 ms |
| 2 (default) | 153 ms | 348 ms |
| 4 | 316 ms | 663 ms |

This is an NVIDIA A10, first with nothing else running on it and then with other jobs keeping it at 100%. The server, the JPEGs and the socket add about 10 ms. In the browser, with two passes, drawing ran at about five pictures a second. The page shows its own frame rate and round trip above the render.

FLUX.2 klein in 4-bit took 4 to 9 seconds per frame on the same busy card.

## How it works

```mermaid
flowchart LR
    D[Drawing, camera,<br>clip or screen] -->|newest frame, JPEG| W[WebSocket]
    W --> T[Medium: tone and grain]
    T --> E[Encode to latents<br>TAESD]
    E --> N[Noise up to the<br>chosen strength]
    N --> U[SD-Turbo U-Net<br>1 to 4 passes]
    U --> X[Decode, JPEG] --> R[Render sheet]
```

The browser sends a frame only after the previous answer has arrived, and the server keeps only the newest one. A slow GPU therefore gives you fewer pictures and never old ones. [docs/ENGINE.md](docs/ENGINE.md) explains the choices and the wire protocol.

| Path | What is there |
|---|---|
| `app/live_engine.py`, `app/live.py` | The engine: strength, passes, grain, media. Its settings and sizes |
| `app/live_session.py` | The WebSocket session |
| `app/clip.py`, `app/video_processor.py` | Clips in and out through ffmpeg, jobs, cancelling |
| `app/pipeline.py`, `app/gpu.py` | Loads one model at a time. Shares it, and starts it without holding up the server |
| `frontend/src/lib/drawing.ts` | The drawing: every stroke is an operation that can be replayed and undone |
| `cli.py` | The same jobs without a browser |

## API

Interactive docs are at `/docs` while the server runs. Requests are form fields.

```bash
# Upload, render, poll, download
curl -F file=@dog.mp4 localhost:7860/api/upload
curl -F uploaded_file=<name from above> -F "prompt=a retriever running through a meadow" \
     -F medium=oil -F strength=0.4 localhost:7860/api/process
curl localhost:7860/api/job/<job_id>
curl -O localhost:7860/api/output/<file>
curl -X DELETE localhost:7860/api/job/<job_id>     # also stops a running render
```

## Settings

| Variable | Default | |
|---|---|---|
| `HOST` | `127.0.0.1` | There is no login. Bind another address only on a network you trust. |
| `PORT` | `7860` | |
| `VIDEOS_DIR` | `videos` | Clips to pick from without uploading |
| `OLLAMA_HOST` | `localhost:11434` | Where Five styles asks for a description |
| `ALLOWED_HOSTS` | | Extra names the server may be reached by. IP addresses and localhost always work. |
| `CORS_ORIGINS` | local UI | Other pages that may call the API |
| `ACCELERATION` | `xformers` | `none` uses PyTorch attention. `tensorrt` needs extra packages, turns off the live canvas and is not tested on the current versions. |

Browsers allow the camera and screen sharing only on `localhost` or HTTPS. For a remote machine, forward the port: `ssh -L 7860:localhost:7860 host`.

## Known limits

- One job at a time. The live canvas takes turns with it. If the job needs another model and the GPU has no room for both, the canvas waits and says so.
- Uploads are deleted a week after they were last rendered. Results stay until you delete them.
- SD-Turbo likes to sign its paintings. The scribble in a corner is an invented signature, not a real one.
- Text, hands and small faces come out badly. That is the model's size showing.

## The 1.58-bit experiment

The repo also holds a quantiser that squeezes the U-Net's weights to −1, 0 and +1, in the style of BitNet. **It does not work as a way to run these models.** Weights rounded after training lose the picture:

![Input frame, the FP16 render, and noise from the ternary U-Net](docs/media/ternary.webp)

| SD-Turbo U-Net | FP16 | Ternary |
|---|---:|---:|
| Weights in memory | 1652 MB | 1364 MB |
| Time per frame, same shared GPU | 257 ms | 296 ms |
| Output | a picture | noise |

BitNet trains with ternary weights from the start. Skipping that step is what breaks here. The code (`app/quantization/`, `scripts/quantize_model.py`) stays for anyone who wants to try quantisation-aware training.

## Develop

```bash
uv sync                                  # with test tools
uv run pytest                            # no GPU needed
uv run ruff check
npm run check --prefix frontend          # types
npm test --prefix frontend               # drawing and undo
npm run build --prefix frontend          # the server serves the build
./scripts/verify.sh                      # all of it
```

[docs/kubernetes](docs/kubernetes/README.md) is an older guide to running StreamDiffusion's own screen demo on Oracle Kubernetes Engine. It does not cover this app.

## Credits

[StreamDiffusion](https://github.com/cumulo-autumn/StreamDiffusion) loads the models and gave the project its start. [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) does the painting, with [TAESD](https://github.com/madebyollin/taesd) as its fast decoder. [FLUX.2 klein](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) renders the five styles. [MonarchRT](https://github.com/Infini-AI-Lab/MonarchRT) handles text to video.

The code is under [Apache 2.0](LICENSE). Model weights have their own licences. Read SD-Turbo's before you use it commercially.
