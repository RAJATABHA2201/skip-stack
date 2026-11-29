read_db /work/flow/sky130hd_ld_top/orfs/results/sky130hd/ld_top/base/6_final.odb
set f [open /work/flow/sky130hd_ld_top/insts.csv w]
set block [ord::get_db_block]
set dbu [[ord::get_db_tech] getDbUnitsPerMicron]
foreach inst [$block getInsts] {
    set m [[$inst getMaster] getName]
    if {[string match "*fill*" $m] || [string match "*tap*" $m] || [string match "*decap*" $m]} { continue }
    set b [$inst getBBox]
    puts $f "[$inst getName],$m,[expr {[$b xMin]/double($dbu)}],[expr {[$b yMin]/double($dbu)}],[expr {[$b getDX]/double($dbu)}],[expr {[$b getDY]/double($dbu)}]"
}
close $f
