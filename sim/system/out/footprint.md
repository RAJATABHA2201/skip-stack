Per column (um2; MIM + standard cells + analog gate area):
- column_sense: 311 (MIM 281, std cells 0, transistor gates 29.9)
- sample_hold: 48 (MIM 47, std cells 0, transistor gates 0.5)
- adc_6bit: 776 (MIM 255, std cells 503, transistor gates 17.7)
- shift_add_18bit: 1021 (MIM 0, std cells 1021, transistor gates 0.0)
- wordline driver per row: 34
Per array: cells 0.1305 mm2, periphery 0.2804 mm2 (2.15x the cells)

| Model | SkipStack silicon (mm2) | footprint, 8 ReRAM dies | footprint, 16 dies | min. stacks (8-high) | PRIMAL >= chiplets | PRIMAL >= mm2 (2D) | Dong footprint |
|---|---|---|---|---|---|---|---|
| Llama-3.2-1B | 247,887 (cells 78,716 + periphery 169,171) | 30,986 | 15,493 | 37 | 15 | 3,412 | 223.9 + LPDDR3 |
| Llama-3-8B | 1,505,410 (cells 478,038 + periphery 1,027,372) | 188,176 | 94,088 | 220 | 104 | 23,660 | 223.9 + LPDDR3 |
| Llama-2-7B | 1,325,358 (cells 420,863 + periphery 904,495) | 165,670 | 82,835 | 194 | 97 | 22,068 | 223.9 + LPDDR3 |
