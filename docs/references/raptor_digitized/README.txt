SkipStack arch-model source extracts (Nov 2026). All PDFs in dl/ (untrusted downloads).
Full text (pdftotext -layout):
  raptor_isca2026.txt   Nair, Hadidi et al., "Early Silicon of Raptor...", ISCA 2026, DOI 10.1109/ISCA66397.2026.00183 (Tables I-V on lines ~510, 666, 699, 765, 1100)
  isaac.txt             Shafiee et al., ISAAC, ISCA 2016 (Table I ~line 449; Table IV ~653)
  puma.txt              Ankit et al., PUMA, ASPLOS 2019 arXiv 1901.10351 (Table 3 ~584; Table 6 ~768; MVMU 2304 ns ~934)
  newton.txt            Nag et al., Newton, arXiv 1803.06913 (Table I ~474)
  raella.txt            Andrulis et al., RAELLA, ISCA 2023 arXiv 2304.07935 (Sec 5.1 ~630; 6.1 ~715)
  hermes_ne.txt         Le Gallo et al., HERMES 64-core PCM chip, Nature Electronics 2023 arXiv 2212.02872 (Table I ~1150; Ext Data Table I ~1376, II ~1405)
  neurram.txt           Wan et al., NeuRRAM, Nature 2022 arXiv 2108.07879
  isscc26_rram_llm.txt  Dong et al., ISSCC 2026 31.1 ReRAM-on-logic LLM accel, arXiv 2605.09375 (spec tables are in fig/isscc26-3.png)
  h2llm.txt             Li et al., H2-LLM, ISCA 2025
  stratum.txt           Pan et al., Stratum, MICRO 2025 arXiv 2510.05245 (Table 1 ~846)
  helios.txt            arXiv 2603.04797
  neurosim_v1p5.txt     NeuroSim V1.5 arXiv 2505.02314
ADC survey: adcsurvey_ISSCC.csv, adcsurvey_VLSI.csv (Murmann ADC survey rev 2026-08-01); filtered: adc_survey_filtered_0p1to2p5GSps_enob2p5to8p5.txt
Raptor figure digitization (from vector PDF paths; DERIVED, not printed numbers in paper):
  fig14_digitized.txt (4K ctx, minimal-card), fig14_batch32_derived.txt
  fig15_16_17_digitized.txt (net latency sweep @1TB/s b=32; net BW sweep @0.5us; iso-card)
  fig18_19_digitized.txt, fig18_batch32_derived.txt (64K: points are max deployable batch), fig19_batch32_derived.txt (speech, 448 ctx)
  Points are (interactivity 1/TPOT [1/s], tok/s/card). Batch labels inferred assuming first point = batch 1 and tok/s/card = B*(1/TPOT)/cards.
  Scripts: fig/svgparse.py, fig/calib*.py, fig/batch32.py, fig/p11.json, fig/p12.json
Subagent extracts (RRAM-CIM macros, eRRAM/ePCM): macros/KEY_FACTS.txt, macros/*.txt
