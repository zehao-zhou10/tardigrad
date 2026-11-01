"""SentencePiece tokenizer wrapper.

Matches what ``scripts/train_tokenizer.py`` produces and what litgpt's
``Tokenizer`` expects. Kept small: the training path uses litgpt's own wrapper.
"""

from __future__ import annotations

from pathlib import Path

import sentencepiece as spm


class TardiGradTokenizer:
    def __init__(self, model_file: str | Path) -> None:
        model_file = Path(model_file)
        if model_file.is_dir():
            model_file = model_file / "tokenizer.model"
        self.sp = spm.SentencePieceProcessor(model_file=str(model_file))

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    @property
    def eos_id(self) -> int:
        return self.sp.eos_id()

    @property
    def bos_id(self) -> int:
        return self.sp.bos_id()

    def encode(self, text: str, bos: bool = True, eos: bool = False) -> list[int]:
        ids = self.sp.encode(text, out_type=int)
        if bos:
            ids = [self.sp.bos_id()] + ids
        if eos:
            ids = ids + [self.sp.eos_id()]
        return ids

    def decode(self, ids: list[int]) -> str:
        return self.sp.decode(ids)
