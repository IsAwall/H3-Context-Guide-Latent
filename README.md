# H3-Context-Guide-Latent

`Add Guide for MiniMax H3 (Latent)`: core `MiniMaxH3AddGuide`, fed from the previous clip's AV latent instead of decoded images. No VAE round trip.

Built and tested against ComfyUI core 0.49.0 (`comfy_extras/nodes_minimax_h3.py`, `comfy/ldm/minimax/{model,vae}.py`).

## Install
```bash
cd ComfyUI/custom_nodes && git clone https://github.com/IsAwall/H3-Context-Guide-Latent
```
Restart ComfyUI. No extra dependencies.

## Self-check
At startup the node builds a real `PackedLayout` with a dummy guide and checks that core still consumes guides as this node writes them: segment kinds, row counts, time anchoring, and the `minimax_keyframes` -> cond-latent path. If any check fails, the node **does not register** and the log shows `[H3 Latent Guide] NOT REGISTERED -- ...`, because the alternative is a guide that is silently ignored. `H3_LATENT_GUIDE_SKIP_CHECK=1` bypasses the check.

## Wiring (replaces Add Guide + Get Image from Batch + Trim Audio Duration)
- `positive`, `latent`: from Reference to Video (or Image to Video), as with core Add Guide.
- `context_latent`: the previous clip's **sampler output LATENT** (before VAE Decode). It must be the same width and height as the target.
- `guide_frames`: tail length, snapped down to 17k+5 (56 = 2.33 s, **73 = 3.04 s**, 90 = 3.75 s).
- `include_audio`: also anchors the previous clip's audio over the same span.
- `frame_idx`: where the guide's first frame lands in the target (0 for continuation).
- Output `guide_frames`: the frames actually anchored. Target frame k corresponds to previous-clip frame `(prev_frames - guide_frames) + k`.

## Why the slice is exact
- The H3 video VAE encodes each 17-frame chunk independently and causally (`encode_temporal`). Keyframe latents are laid out on the 1,4,4,4,4 per-token pattern (`PackedLayout`). A 17m+5 tail of a 17K+5 clip always starts on a chunk boundary, so it has the same structure as a fresh encode.
- The video latent format is identity, and LATENT outputs carry audio in audio-VAE space, so the slice is in the space `vae.encode()` / `audio_vae.encode()` produce.
- Audio is a separate keyframe at a fractional frame index (the same kind of entry core's context-window code makes), so its first sample is aligned exactly. The audio guide starts 0–17 ms after the video guide, depending on chunk phase.

## Note on core Add Guide
Core crops a multi-frame `image` batch **from the front** down to 17k+5. A 72-frame "last 3 s" batch anchors only its first 56 frames, so the previous clip's final 16 frames are never guided.

## License
GPL-3.0, matching ComfyUI.
