read_liberty /OpenROAD-flow-scripts/flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
read_db /work/flow/orfs/results/sky130hd/psum_reduce/base/6_final.odb
read_sdc /work/flow/orfs/results/sky130hd/psum_reduce/base/6_final.sdc
read_spef /work/flow/orfs/results/sky130hd/psum_reduce/base/6_final.spef
read_vcd -scope tb/dut /work/out/psum_reduce_gate.vcd
report_power -digits 6
report_checks -path_delay max -digits 3
report_design_area
