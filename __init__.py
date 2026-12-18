"""Add Guide for MiniMax H3 (Latent): core MiniMaxH3AddGuide, fed from the previous clip's latent.

Core MiniMaxH3AddGuide takes pixels and runs vae.encode() on them, so a continuation guide built from
a decoded clip goes latent -> pixels -> latent before the model sees it. This node slices the tail of the
previous clip's AV latent instead and emits the same "minimax_keyframes" entries core builds, so the
guide is the previous generation's own numbers.

Why a slice is a valid stand-in for a fresh encode (ComfyUI 0.49.0 source):
- the video VAE encodes each 17-frame chunk on its own (encode_temporal), causal inside a chunk, and the
  model lays keyframe latents out on the 1,4,4,4,4 per-token frame pattern (PackedLayout). A slice
  that starts on a 17-frame chunk boundary has exactly that structure. A tail of 17m+5 frames
  of a 17K+5 frame clip always starts on one.
- the video latent format is identity and LATENT outputs carry audio in audio-VAE space,
  so the slice lives in the space vae.encode()/audio_vae.encode() would have produced.
- audio rides as its own keyframe, anchored at a fractional frame index so its first latent sample
  lines up exactly with its source time (core's context-window code emits the same kind of entry).
"""

import logging
import math
import os

import node_helpers
from comfy.ldm.minimax.model import FRAME_PER_TOKEN, FRAME_RESCALE
from comfy_api.latest import ComfyExtension, io


def _video_latent_t(frame_count):
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def _frame_count(latent_t):
    return sum(FRAME_PER_TOKEN[k % 5] for k in range(latent_t))


def _av_tensors(latent, name):
    samples = latent["samples"]
    if (not getattr(samples, "is_nested", False) or len(samples.tensors) != 2
            or samples.tensors[0].ndim != 5 or samples.tensors[0].shape[1] != 24):
        raise ValueError("{} must be a MiniMax H3 AV latent (sampler output, not decoded images)".format(name))
    return samples.tensors[0], samples.tensors[1]


class MiniMaxH3AddGuideLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AddGuideLatent",
            display_name="Add Guide for MiniMax H3 (Latent)",
            category="model/conditioning/minimax",
            description="Anchor the tail of a previous clip's AV latent as a guide clip, with no VAE round trip. "
                        "Same conditioning as core Add Guide for MiniMax H3.",
            inputs=[
                io.Conditioning.Input("positive"),
                io.Latent.Input("latent", tooltip="Target AV latent (the empty latent from Reference to Video / Image to Video)."),
                io.Latent.Input("context_latent", tooltip="Previous clip's AV latent: the sampler output, before VAE Decode. Same width and height as the target."),
                io.Int.Input("guide_frames", default=73, min=5, max=3600, step=17,
                             tooltip="Tail length to anchor, snapped down to 17k+5: 56 = 2.33 s, 73 = 3.04 s, 90 = 3.75 s."),
                io.Boolean.Input("include_audio", default=True, tooltip="Also anchor the previous clip's audio over the same span."),
                io.Int.Input("frame_idx", default=0, min=-9999, max=9999,
                             tooltip="Target frame the guide's first frame lands on. Negative counts from the end."),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Int.Output(display_name="guide_frames", tooltip="Frames actually anchored (after snapping). Use for join/trim maths."),
            ],
        )

    @classmethod
    def execute(cls, positive, latent, context_latent, guide_frames, include_audio, frame_idx) -> io.NodeOutput:
        video, audio = _av_tensors(latent, "latent")
        ctx_video, ctx_audio = _av_tensors(context_latent, "context_latent")
        if ctx_video.shape[3:] != video.shape[3:]:
            raise ValueError("context_latent is {}x{} px but the target is {}x{} px; latent guides cannot be resized".format(
                ctx_video.shape[4] * 16, ctx_video.shape[3] * 16, video.shape[4] * 16, video.shape[3] * 16))

        frame_count = _frame_count(video.shape[2])
        ctx_frame_count = _frame_count(ctx_video.shape[2])

        # 17k+5, no longer than the context clip
        g = min(guide_frames, ctx_frame_count)
        g = 5 if g < 5 else g - (g - 5) % 17
        gt = _video_latent_t(g)
        t0 = ctx_video.shape[2] - gt
        src_frame = ctx_frame_count - g
        if t0 % 5 != 0:  # cannot happen for a 5K+2 token context, guard against odd latents
            raise ValueError("context_latent has {} latent frames, not on the H3 5k+2 grid".format(ctx_video.shape[2]))

        idx = frame_idx if frame_idx >= 0 else frame_count + frame_idx
        if idx < 0 or idx + g > frame_count:
            raise ValueError("a {} frame guide at frame_idx {} does not fit in the target's {} frames".format(g, frame_idx, frame_count))

        keyframes = list(positive[0][1].get("minimax_keyframes", []))
        keyframes.append({"resolved_frame_index": idx, "latent": ctx_video[:1, :, t0:].clone()})

        if include_audio:
            # shared time axis: FRAME_RESCALE per pixel frame, 1.0 per audio latent frame
            t_src = FRAME_RESCALE * src_frame
            a0 = math.ceil(t_src - 1e-6)
            if a0 < ctx_audio.shape[-1]:
                a_idx = idx + (a0 - t_src) / FRAME_RESCALE
                max_rt = math.floor(audio.shape[-1] - FRAME_RESCALE * a_idx)
                if max_rt < 1:
                    raise ValueError("frame_idx {} is past the end of the target's audio track".format(frame_idx))
                a1 = min(ctx_audio.shape[-1], a0 + max_rt)
                keyframes.append({"resolved_frame_index": a_idx, "audio_latent": ctx_audio[:1, ..., a0:a1].clone()})

        positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})
        return io.NodeOutput(positive, g)


def _self_check():
    """Prove core still consumes guides the way this node writes them. Returns None or the failure."""
    import torch
    import comfy.model_base
    from comfy.ldm.minimax.model import PackedLayout

    text_len, lt, lh, lw, at = 4, 7, 4, 4, 37
    video_kf = {"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 2, lh, lw)}
    audio_kf = {"resolved_frame_index": 0.2, "audio_latent": torch.zeros(1, 32, 2, 3)}
    base = PackedLayout(text_len, lt, lh, lw, at)
    lay = PackedLayout(text_len, lt, lh, lw, at, keyframes=[video_kf, audio_kf])
    kinds = [k for _, _, k in lay.segments]
    if "cond" not in kinds or "cond_audio" not in kinds:
        return "PackedLayout no longer emits cond/cond_audio segments for minimax_keyframes (got {})".format(kinds)
    frame_rows = (lh // 2) * (lw // 2)
    if lay.seq_len - base.seq_len != 2 * frame_rows + 3 * 2:
        return "guide rows changed size: {} extra rows, expected {}".format(lay.seq_len - base.seq_len, 2 * frame_rows + 6)
    seg = {k: (a, b) for a, b, k in lay.segments}
    t_video = float(lay.position_ids[seg["cond"][0], 0])
    t_audio = float(lay.position_ids[seg["cond_audio"][0], 0])
    if abs(t_video - text_len) > 1e-6 or abs(t_audio - (text_len + FRAME_RESCALE * 0.2)) > 1e-6:
        return "guide time anchoring changed: video t={}, audio t={}".format(t_video, t_audio)
    cl = comfy.model_base.MiniMaxH3._cond_latents([video_kf, audio_kf], [])
    if len(cl.get("cond_video_latents", [])) != 1 or len(cl.get("cond_audio_latents", [])) != 1:
        return "model no longer reads keyframe 'latent'/'audio_latent' entries"
    import inspect
    if '"minimax_keyframes"' not in inspect.getsource(comfy.model_base):
        return "model_base no longer reads the minimax_keyframes conditioning key"
    return None


class H3LatentGuideExtension(ComfyExtension):
    async def get_node_list(self):
        if os.environ.get("H3_LATENT_GUIDE_SKIP_CHECK") == "1":
            logging.warning("[H3 Latent Guide] self-check skipped (H3_LATENT_GUIDE_SKIP_CHECK=1)")
            return [MiniMaxH3AddGuideLatent]
        try:
            problem = _self_check()
        except Exception as e:  # core internals moved or renamed
            problem = "{}: {}".format(type(e).__name__, e)
        if problem:
            logging.error("[H3 Latent Guide] NOT REGISTERED -- core changed how H3 guides are consumed: %s. "
                          "The node would be silently ignored, so it is disabled. Pin ComfyUI core or update this node.", problem)
            return []
        logging.info("[H3 Latent Guide] self-check passed")
        return [MiniMaxH3AddGuideLatent]


async def comfy_entrypoint() -> H3LatentGuideExtension:
    return H3LatentGuideExtension()
