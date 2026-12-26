# Third-party notices - Hexora NPU skeleton

The Q4_0 tiled kernel in `npu/hexora_npu_impl.c` was written for Hexora.
Its high-level design (int8 quantized activations per 32-element block,
`vrmpy`-style byte dot products, 32x32 tiled Q4_0 layout with f16 row scales)
was inspired by the publicly documented MobiInfer-Android HTP backend
(https://github.com/IPADS-SAI/Mobiinfer-Android, v0.5.12, Apache-2.0).
No MobiInfer source code is copied: all C/HVX implementation, data
structures, FastRPC IDL/client, slab cache and FFN composition are original
Hexora code.

The rest of the Hexora engine (Rust modules, OpenAI server, tokenizer,
quantization, attention/SSM/MoE code) is original code and contains no
MobiInfer source.
