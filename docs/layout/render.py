# KLayout batch render of the routed GDS files (run inside the ORFS container: klayout -zz -r render.py)
import pya, os
jobs = [
    ("sim/logic/flow/sky130hd_ld_top/orfs/results/sky130hd/ld_top/base/6_final.gds", "sky130hd.lyp", "logic_die_ld_top_sky130hd"),
    ("sim/logic/flow/asap7_ld_top/orfs/results/asap7/ld_top/base/6_final.gds", "asap7.lyp", "logic_die_ld_top_asap7"),
    ("sim/logic/flow/sky130hd_sparse_prog/orfs/results/sky130hd/sparse_prog/base/6_final.gds", "sky130hd.lyp", "L3_sparse_prog_sky130hd"),
    ("sim/logic/flow/sky130hd_bitplane_sched/orfs/results/sky130hd/bitplane_sched/base/6_final.gds", "sky130hd.lyp", "L2_bitplane_sched_sky130hd"),
    ("sim/logic/flow/sky130hd_sar_ctrl/orfs/results/sky130hd/sar_ctrl/base/6_final.gds", "sky130hd.lyp", "sar_ctrl_sky130hd"),
]
root = "/work"
for gds, lyp, name in jobs:
    path = os.path.join(root, gds)
    if not os.path.exists(path):
        print("missing", gds); continue
    lv = pya.LayoutView()
    lv.load_layout(path, 0)
    lv.load_layer_props(os.path.join(root, "docs/layout", lyp))
    lv.max_hier()
    lv.set_config("background-color", "#ffffff")
    lv.set_config("grid-visible", "false")
    lv.set_config("text-visible", "false")
    lv.zoom_fit()
    out = os.path.join(root, "docs/layout", name + ".png")
    lv.save_image(out, 2400, 2400)
    ly = lv.cellview(0).layout()
    bb = ly.top_cell().bbox()
    print(name, "die um", round(bb.width() * ly.dbu, 1), "x", round(bb.height() * ly.dbu, 1))
