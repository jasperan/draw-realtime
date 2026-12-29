# The live engine

How `app/live_engine.py` and `app/live_session.py` turn a drawing into a picture, and why they work the way they do.

## One frame in, that frame out

StreamDiffusion is fast because it batches the denoising steps of neighbouring frames. Step two of frame 7 runs next to step one of frame 8. On a steady video that costs nothing. On a drawing it hurts twice: the picture you get belongs to an earlier drawing, and the last stroke never shows up because no further frame pushes it out.

`LiveEngine` uses the models StreamDiffusion has loaded and runs every step of a frame before it returns. The seed fixes the noise, so the same drawing gives the same picture and nothing shimmers while your hand rests.

Clips still go through StreamDiffusion's own stream when you ask for a style preset instead of a medium. `app/clip.py` then shifts the output back by the length of the batch, so picture and sound line up.

## Strength

Strength maps to the noise level the first step starts from, between 250 and 999 of the scheduler's 1000 levels. Below 250, SD-Turbo hands the input back almost unchanged. At 999 nothing of the drawing is left. Further steps are spaced evenly from there down, so more passes refine the picture and do not move it further away.

## Paper grain

Flat colour is the hard case. A filled shape has no texture, and at low strength the model sees no reason to add any: you get your drawing back, slightly blurred. Raising the strength adds texture but loses the shapes.

Grain breaks that trade. Noise is added to the *input*, before the encoder, and the model reads it as detail that it has to explain. The shapes stay and the surface becomes paint, grass or stone.

![Two rows of renders at rising strength. Without grain the shapes stay flat, with grain they turn into paint and rock at the same strength](media/grain.webp)

Drawings start at 0.5. Video brings texture of its own and starts at 0.35.

## Clips

Every frame of a clip is rendered on its own, from the same noise and the same grain. Two things keep the result together:

- **Words that describe what is there.** "A golden retriever" over a clip of a golden retriever stays put at strength 0.45. "A red fox" over the same clip makes the model choose a pose again in every frame, and it does not always choose the same one.
- **The same noise.** Backgrounds hold still because nothing about them changes between frames.

The U-Net takes sizes in steps of 64 pixels. A clip is squeezed the last few percent into the nearest such size and stretched back afterwards, so nothing is cropped and the shape stays exact.

## Media

A medium is a row in `MEDIUMS` in `app/config.py`. Words alone cannot take the colour out of a red apple at low strength, because the input still says red. So each medium also carries:

- **tone**, applied to the input: saturation, contrast and exposure. Pencil removes the colour. Neon night turns the lights down.
- **grain size**: fine for a photograph, coarse for oil.
- **emphasis**: how far the prompt embedding is pushed away from the bare subject. Distilled models have no guidance scale to turn up, and this does a similar job.

## Protocol

One WebSocket at `/ws/live`. Text messages are JSON, binary messages are frames.

Client to server:

| Message | |
|---|---|
| `{"model": "sd-turbo", "prompt": "a hill", "medium": "oil", "strength": 0.5, "steps": 2, "seed": 2, "grain": 0.5}` | Settings. Send any subset, the rest keeps its value. |
| `uint32` frame number, little-endian, then a JPEG, PNG or WebP | A frame. It is cropped to the nearest shape with about 512 × 512 pixels' worth of area. |

Server to client:

| Message | |
|---|---|
| `{"type": "status", "state": "loading" \| "ready" \| "busy" \| "error", ...}` | `model` names what is loading. `doing` is the job that has the GPU: `clip`, `styles` or `text`. `detail` explains an error, and `frame` is the number of the frame it belongs to, or null for settings. |
| `uint32` frame number, `float32` milliseconds on the GPU, then a JPEG | The picture of that frame. |

The server renders the newest frame it has and drops the ones before it. A client that waits for each answer before sending again never builds up a queue. Every frame that is not dropped gets one answer, a picture or an error with its number, and the session goes on.

The server repeats its last status every five seconds. If a client waits for a picture and hears nothing for 15 seconds, the connection is gone, even if nobody closed it, and the page opens a new one.

While a clip or five styles render, the canvas takes turns with them: it gets the GPU between two frames, and with FLUX between two steps of a frame. If the job uses another model, the canvas model stays on the GPU next to it. Where the two do not fit, the canvas is told `busy` until the job is done.

The socket checks `Host` and `Origin` like the rest of the API, so another web page cannot open it from your browser.
