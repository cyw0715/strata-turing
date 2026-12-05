# [Engine] Add opt-in SM75 decode kernels for strata-split

This change adds opt-in decode kernels for the 0.2.22 split engine on two Linux SM75 cards. It supports the IQ2_XXS and IQ2_XS blocks present in mixed packs and keeps routed Q2_0 blocks in their original encoding when that path is enabled.

Related to [#7224](https://github.com/Niko1221/Strata/issues/7224#issuecomment-7190814032). The GDN prompt changes covered by [#7756](https://github.com/Niko1221/Strata/pull/7756) are outside this change. On the 0.2.22 base, set `FNX_PF_GDN_CHUNK=0` to use the existing row recurrence on SM75.

`STRATA_SPLIT_SM75_COMPUTE` defaults to off. A locally built split executable exposes separate switches for warp attention, fused expert gate/up, integer Tensor Core down projections and shape-specific Q8 kernels. The CUDA launchers retain reference paths for ineligible shapes.

## Validation collected

- Base `c2347740` (Strata 0.2.22). Proposed compute revision `bddafe0c`. Hardware target for local verification is two NVLink-connected 22 GiB RTX 2080 Ti cards, Linux, CUDA 13.0.
- The Q8 CPU-oracle fixture covered both runtime switch settings and both physical cards on earlier compute revision `c5055b1a`. Its Compute Sanitizer run reported zero errors and zero leaked allocations. All numerical fixtures now compile at `bddafe0c`. The final-revision GPU executions are pending.
- The optional HC staging experiment did not show a repeatable full-model speed benefit and is absent from the proposed patch.
- The terminal launcher on 0.2.22 rejects the local IQ3_XXS pack and the dual 22 GiB memory plan even with `STRATA_SPLIT_ALLOW_UNTESTED=1`. The hardware run selects the locally built split executable directly. A terminal launch decision and a native engine start are distinct checks.

**Local preparation only.** Add exact final CUDA on/off and HIP logs, CPU/Python and numerical/sanitizer results, default-path comparison and individual same-day throughput runs before publishing.
