# 时序约束文件
# 目标频率: 100MHz

create_clock -period 10.000 -name sys_clk [get_ports clk]

set data_inputs [remove_from_collection [all_inputs] [get_ports clk]]

set_input_delay -clock sys_clk -max 2.0 $data_inputs
set_input_delay -clock sys_clk -min 0.5 $data_inputs
set_output_delay -clock sys_clk -max 2.0 [all_outputs]
set_output_delay -clock sys_clk -min 0.5 [all_outputs]
