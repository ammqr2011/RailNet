# Magic DRC of a block's streamed GDS with its hard macros as their LEF abstracts.
#
# OpenRAM's sky130 SRAM macros are DRC-clean under the SRAM core rules, which Magic's
# full deck does not apply when it reads their bit cells from GDS (their marker layers,
# 33/42, 33/43, 22/21, 22/22, 235/0, are unknown to it): a GDS-mode check of the SRAM tile
# reported every bit cell. Here each macro is defined first from its LEF -- pins and
# obstructions on li1..met4 -- and the GDS reader keeps that definition (noduplicates),
# so everything the flow placed and routed (standard cells from their GDS, taps included,
# and every wire, also against the macros' pins and obstructions) is checked in full, and
# the macros' insides, verified by their vendor, are not.
#
#   magic -dnull -noconsole -rcfile <pdk>/sky130A/libs.tech/magic/sky130A.magicrc \
#       drc_macro_abstract.tcl   (env: GDS, TOP, MACRO_LEFS, REPORT)

drc off
foreach lef $::env(MACRO_LEFS) {
    lef read $lef
}
gds noduplicates true
gds read $::env(GDS)
load $::env(TOP)
select top cell
drc euclidean on
drc style drc(full)
drc check
drc catchup
set result [drc listall why]
set oscale [cif scale out]
set fout [open $::env(REPORT) w]
set total 0
foreach {why boxes} $result {
    set n [llength $boxes]
    set total [expr {$total + $n}]
    puts $fout "$n\t$why"
    foreach box [lrange $boxes 0 4] {
        puts $fout [format "\t%.3f %.3f %.3f %.3f um" \
            [expr {$oscale * [lindex $box 0]}] [expr {$oscale * [lindex $box 1]}] \
            [expr {$oscale * [lindex $box 2]}] [expr {$oscale * [lindex $box 3]}]]
    }
}
puts $fout "TOTAL\t$total"
close $fout
puts "DRC total: $total"
quit -noprompt
