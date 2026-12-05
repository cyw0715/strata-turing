# [Engine] Add opt-in split-engine memory reuse on SM75

On two 22 GiB RTX 2080 Ti cards with 32 GB of system memory, the split engine needs room for expert weights, PLE rows and inference buffers at the same time. This change adds a bounded cold-expert placement, demand reads for PLE rows and a decode cache that can borrow idle prompt staging and KV storage.

Related to [#7224](https://github.com/Niko1221/Strata/issues/7224#issuecomment-7190814032). This is the memory change in the agreed series. It uses the host transport and the existing model math.

With `STRATA_SPLIT_SM75_MEMORY=ON`, the operator can set a cold-expert RAM target and enable the direct PLE reader. Hot experts stay on the GPU without a duplicate host copy. For single-lane decode, the expert cache may take idle staging or unused KV storage and must return it before the next prompt, lane change or KV expansion. Too little pinned RAM or VRAM causes the model to reject the load. Reducing the host target requires more VRAM.

## Validation collected

- Base `c2347740` (Strata 0.2.22). Standalone memory revision `bb9fbb1b`. Two 22 GiB RTX 2080 Ti cards on Linux, CUDA 13.0, 280 W per card.
- CPU preset built and CTest reported 173 passed, 4 skipped and 0 failed on the standalone revision.
- The standalone revision built with the CUDA memory option on and off. Both binaries passed the packaging `nm -D --undefined-only` peer-symbol check and all 11 split CPU tests. The gfx1201 HIP build and its split CPU tests also passed. The host has CUDA cards, so HIP hardware execution remains untested.
- The standalone CUDA reclamation fixture ran on both cards. Compute Sanitizer memcheck and full leak check reported zero errors and zero leaked allocations for that fixture.
- The combined validation tree `b698a754` ran the IQ3_XXS model with the same staged and KV-only settings on both cards. The staging run occupied and restored 750 slots per card. The KV-only run occupied and restored 170 per card. In each run a second prefill restored the host addresses, then a decode completed.

## Limits of this evidence

The local IQ3_XXS pack contains IQ2_XS blocks. The 0.2.22 standalone split loader encounters GGML type 17 with this pack, so the real-model reclamation result required the compute enablement in the combined tree. The synthetic reclamation fixture ran on the standalone memory revision. The terminal launch checks on this machine still reject the pack and memory plan even with `STRATA_SPLIT_ALLOW_UNTESTED=1`. The hardware run invokes the locally built engine directly.

**Local preparation only.** Add the Python rerun, default-path identity checks and individual same-day throughput runs before publishing.
