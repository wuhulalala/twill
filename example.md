Summary
Inline the Python launch helpers for flash_mla_sparse_fwd: remove _flash_mla_sparse_fwd_triton and _flash_mla_sparse_fwd_tle.
Launch both the Triton baseline and the TLE fast path directly from the public wrapper.
Use the same Triton-style grid function for both paths:
def triton_grid(META):
    return (triton.cdiv(HQ, META["BH"]) * SQ,)
Update the TLE kernel to decode the 1D grid pid internally instead of using program_id(1).
Compute shared launch metadata such as TD, DP, TDP, G, RH, BH, and BK once in the wrapper.
Remove wrapper-side q.reshape(...), output.reshape(...), and q_tail construction. TLE TensorDescriptors now use the original q and output tensors directly; the tail path reads from offset D in the original Q descriptor.
Keep the public API and output allocation behavior unchanged.
Performance test
GPU: NVIDIA H800
Environment: conda run -n flagtree, PYTHONPATH=/root/repos/flagtree/python:/root/repos/FlagGems-vllm/src
Workload settings: h_kv=1, d_v=512, sm_scale=0.5, attn_sink provided, topk_length=None
Benchmark settings: warmup=10, iter=30, median latency
Performance ratios use throughput semantics: baseline_latency / candidate_latency, so larger is better.
Performance vs vLLM and Triton
s_q	s_kv	h_q	d_qk	topk	vLLM latency(ms)	Triton latency(ms)	TLE latency(ms)	Triton perf/vLLM	TLE perf/vLLM	TLE perf/Triton
4096	8192	128	576	2048	3.763712	6.791088	3.986080	0.554x	0.944x	1.704x
4096	32768	128	576	2048	4.342752	7.487360	4.474480	0.580x	0.971x	1.673x
4096	65536	128	576	2048	4.480416	8.052416	4.421120	0.556x	1.013x	1.821x
4096	98304	128	576	2048	4.562896	7.841824	5.040992	0.582x	0.905x	1.556x
4096	131072	128	576	2048	4.614560	7.965472	4.965856	0.579x	0.929x	1.604x
4096	8192	64	512	512	0.585792	0.980272	0.749088	0.598x	0.782x	1.309x
4096	32768	64	512	512	0.630816	1.113472	0.796352	0.567x	0.792x	1.398x
4096	49152	64	512	512	0.691680	1.136720	0.805280	0.608x	0.859x	1.412x
4096	65536	64	512	512	0.716256	1.116336	0.830448	0.642x	0.862x	1.344x
4096	8192	128	512	1024	1.928768	3.236096	2.287968	0.596x	0.843x	1.414x
4096	32768	128	512	1024	1.976000	3.672880	2.294448	0.538x	0.861x	1.601x
4096	49152	128	512	1024	2.052784	3.828816	2.426624	0.536x	0.846x	1.578x
4096	65536	128	512	1024	2.093568	3.804096	2.468128	0.550x	0.848x	1.541x
Avg	-	-	-	-	2.495385	4.386681	2.734374	0.575x	0.879x	1.528x
Accuracy notes
The benchmark compares all returned tensors against vLLM for every row above. Observed TLE-vs-vLLM differences were:

output max absolute diff: up to 4.883e-04
max_logits max absolute diff: 0.000e+00
lse max absolute diff: up to 1.431e-06