| Paper | Model, workload | Paper mJ/token (basis) | Paper ms/token | SkipStack mJ/token (decode) | SkipStack ms/token | Energy ratio | Speed ratio |
|---|---|---|---|---|---|---|---|
| PRIMAL | Llama-3.2-1B, 1024/1024 | 4.6 (incl. prefill) | — | 5.0 | 0.256 | 0.93× | — |
| PRIMAL | Llama-3.2-1B, 2048/2048 | 7.9 (incl. prefill) | — | 5.2 | 0.273 | 1.50× | — |
| PRIMAL | Llama-3-8B, 1024/1024 | 54.9 (decode) | 5.73 | 27.0 | 0.517 | 2.03× | 11.1× faster |
| PRIMAL | Llama-3-8B, 2048/2048 | 77.1 (decode) | 8.05 | 27.4 | 0.551 | 2.82× | 14.6× faster |
| Dong ISSCC'26 | LLaMA2-7B (W4A8, spec. decoding), MT-Bench 454/512 | 232.8 (incl. prefill) | 56.12 | 23.1 | 0.501 | 10.09× | 111.9× faster |
| Dong ISSCC'26 | LLaMA3-8B (W4A8, spec. decoding), MT-Bench 454/512 | 286.0 (incl. prefill) | 71.02 | 26.2 | 0.497 | 10.93× | 142.8× faster |
