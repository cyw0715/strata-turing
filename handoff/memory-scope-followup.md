Would you be open to reviewing the memory change as a separate draft while the transport question above is pending? It builds without the CUDA peer option and uses the existing host exchange.

On two 22 GiB RTX 2080 Ti cards and 32 GiB RAM, the first 0.2.22-based comparison with IQ3_XXS measured 49.97 → 73.73 decode tok/s when lending idle prompt staging and KV storage. Prefill was 2,057.79 and 2,055.99 tok/s, respectively. Both runs generated the same 4,096 tokens from a 32,768-token prompt. The standalone memory revision builds with its CUDA option on and off and compiles for gfx1201.

The stock 0.2.22 split loader cannot read this pack's GGML type 17. The full-model pair uses a test tree with the format support enabled in both arms. I can show the exact standalone build checks, reclamation tests, and paired hardware runs. Could your sm_86 pair cover the release-versus-option-off token, memory-plan, and throughput checks, or would you prefer to wait for that evidence before a draft?
