#!/usr/bin/env python3
"""Make ComfyUI-SAM2's GroundingDINO text encoder work with transformers 4 and 5.

transformers 5 removed `get_extended_attention_mask`, `invert_attention_mask`
and the encoder's `head_mask`/`return_dict` arguments, and renamed its cache
argument. GroundingDINO only runs BERT as a plain encoder, so the wrapper needs
none of them: it builds the additive attention mask itself.
"""

from __future__ import annotations

import ast
from pathlib import Path

MARKER = "# custom-wan: encoder-only forward, transformers 4 and 5"
INIT_OLD = """
        self.get_extended_attention_mask = bert_model.get_extended_attention_mask
        self.invert_attention_mask = bert_model.invert_attention_mask
"""
BODY_START = "        output_attentions = (\n            output_attentions if output_attentions"
BODY_END = "class TextEncoderShell(nn.Module):"
BODY_NEW = f"""        {MARKER}
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if encoder_hidden_states is not None or past_key_values is not None:
            raise ValueError("GroundingDINO runs BERT as an encoder only")
        source = input_ids if input_ids is not None else inputs_embeds
        input_shape = source.shape[:2]
        if attention_mask is None:
            attention_mask = torch.ones(input_shape, device=source.device)
        if token_type_ids is None:
            token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=source.device)

        hidden_states = self.embeddings(
            input_ids=input_ids,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
        )
        # GroundingDINO passes a (batch, from, to) mask so that each phrase only
        # attends to itself; a (batch, to) padding mask is accepted as well.
        if attention_mask.dim() == 3:
            attention_mask = attention_mask[:, None, :, :]
        else:
            attention_mask = attention_mask[:, None, None, :]
        dtype = hidden_states.dtype
        additive_mask = (1.0 - attention_mask.to(dtype)) * torch.finfo(dtype).min

        sequence_output = self.encoder(hidden_states, attention_mask=additive_mask)[0]
        pooled_output = self.pooler(sequence_output) if self.pooler is not None else None
        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
        )


"""


def repair_sam2(comfyui: Path) -> bool:
    path = (
        comfyui / "custom_nodes" / "ComfyUI-SAM2" / "local_groundingdino"
        / "models" / "GroundingDINO" / "bertwarper.py"
    )
    if not path.is_file():
        return False
    source = path.read_text(encoding="utf-8")
    if MARKER in source or INIT_OLD not in source:
        # Already patched, or upstream no longer uses the removed methods.
        return False
    start, end = source.find(BODY_START), source.find(BODY_END)
    if start < 0 or end < start:
        print(f"[node-repair] WARNING: {path} changed upstream; not patched")
        return False
    patched = source[:start] + BODY_NEW + source[end:]
    patched = patched.replace(INIT_OLD, "", 1)
    ast.parse(patched)
    path.write_text(patched, encoding="utf-8", newline="")
    print(f"[node-repair] Patched {path}")
    return True
