# Flash Attention Vivado 综合脚本
# 目标: Zynq-7020 (xc7z020clg484-1)
# 用途: 获取资源利用率和时序报告 (不下板)

set script_dir [file dirname [file normalize [info script]]]
set proj_root  [file dirname $script_dir]
set sim_dir    [file join $proj_root sim]

file mkdir $sim_dir

# 创建工程
create_project flash_attn_synth [file join $proj_root vivado_proj] -part xc7z020clg484-1 -force

# 添加顶层实际使用的源文件。草稿/未实例化模块不加入综合文件集。
set rtl_files [list \
    [file join $proj_root rtl core flash_attn_params.vh] \
    [file join $proj_root rtl core exp_approx.v] \
    [file join $proj_root rtl memory sram_dp.v] \
    [file join $proj_root rtl top flash_attention_top.v] \
]
add_files -norecurse $rtl_files
set_property include_dirs [list [file join $proj_root rtl core]] [current_fileset]

foreach source_file [get_files] {
    set_property library work $source_file
}

# 添加约束
add_files -fileset constrs_1 -norecurse [file join $proj_root constraints timing.xdc]

# 添加exp LUT初始化文件。仿真和综合前请先运行 make vectors。
set exp_lut_file [file join $proj_root sim vectors exp_lut.hex]
if {[file exists $exp_lut_file]} {
    add_files -fileset sources_1 -norecurse $exp_lut_file
    set_property file_type {Memory Initialization Files} [get_files $exp_lut_file]
} else {
    puts "WARNING: sim/vectors/exp_lut.hex not found. Run make vectors before synthesis."
}

# 设置顶层模块
set_property top flash_attention_top [current_fileset]

# 运行综合
cd $sim_dir
launch_runs synth_1 -jobs 4
wait_on_run synth_1

# 打开综合结果
open_run synth_1

# 生成报告
report_utilization -file [file join $sim_dir utilization_report.txt]
report_timing_summary -file [file join $sim_dir timing_report.txt]
report_power -file [file join $sim_dir power_report.txt]

puts "=== Synthesis Complete ==="
puts "Reports saved to sim/ directory"

close_project
