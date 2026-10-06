"""Registers synthesis must keep apart.

A value every tile needs -- the activation each lane accumulates -- is registered in every
tile, so each tile's lanes read a copy next to them. Those registers hold the same bits,
and synthesis merges identical flip-flops: Yosys's opt_merge left one activation register
for the whole grid, its negation (the term's sign) feeding all 36 lanes' adders of the
12-tile card across the device -- the Artix-7 card's critical path, 15.2 of its 18.4 ns
routing (results/artix7_card_pnr_t12_cg3_rmwreg_abort.json).

``LOCAL_COPY`` marks such a register's signal: Vivado reads ``equivalent_register_removal``
and ``keep`` from the exported Verilog's ``reg`` declarations; Yosys merges cells and
looks at no wire attribute, so its scripts run ``YOSYS_KEEP_LOCAL_COPIES`` first, which
sets ``keep`` on the flip-flops behind every marked signal.
"""

LOCAL_COPY = {"equivalent_register_removal": "no", "keep": "true"}

YOSYS_KEEP_LOCAL_COPIES = (
    "setattr -set keep 1 a:equivalent_register_removal=no %ci1:+$dff,$adff[Q] c:* %i"
)
