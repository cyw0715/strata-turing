# CUDA transport validation at `068c40eb`

The 0.2.22 reference is `c2347740`. The source hashes in [the check record](local-check-results.json)
were verified against the exact Git objects. CUDA and HIP builds were run on Linux.
CUDA hardware is two NVLink-connected 22 GiB RTX 2080 Ti cards. The HIP build used gfx1201
and host tests. AMD hardware execution was not run.

- [Standalone CUDA checks](local-check-results.json) include both CMake option states, the no-peer import check,
  the peer fixtures and their sanitizer results. The aggregate status includes a failed [NCCL sanitizer
  control](nccl-memcheck-control.txt). That run reported zero memory errors and leaks but the NCCL application
  returned an asynchronous CUDA error. The [repeated NCCL control and fault cases](nccl-repeat.json)
  ran without the sanitizer and succeeded.
- The [CPU and docs results](cpu-docs.json) are separate. The standalone HIP split CPU selection was 16/16.
- The [nine model runs](results.json) are an adapted 0.2.22 integration build with the same memory and compute
  support in every arm. It uses two cards at 280 W, 32,768 prompt tokens, 4,096 output tokens, zero reused tokens
  and a 65,536 context. Paths are represented by placeholders. Raw settings, driver/binary/prompt hashes,
  token digests and individual measurements are preserved. The prompt itself is withheld.
- The standalone release and transport-off full-model identity gate still needs a compatible model and sufficient
  memory. The local IQ3_XXS pack cannot be parsed by the unadapted split loader.
