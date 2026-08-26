Place the original model checkpoints here before export:

- `models/MOSS-TTS-Nano-100M/`
- `models/MOSS-Audio-Tokenizer-Nano/`

Model weights are intentionally ignored by git.

For already converted AX650 artifacts, use the companion Hugging Face repository:

```text
https://huggingface.co/AXERA-TECH/MOSS-TTS-Nano.AXERA
```

Do not copy `.axmodel`, `.onnx`, `.data`, `.pt`, or `.bin` files into this GitHub source
repository. They belong in the Hugging Face model repository or are generated locally by
the conversion scripts.
