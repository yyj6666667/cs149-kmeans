下面三张图是我近期“不务正业”的工作， 简单的计算任务通过消融设计看到了通用的insight， 很是满足和过瘾。

1. 将working set size 控制在L1/L2/DRAM， 通过scaling的损失间接证明了memory bound的存在。
[![工作集大小对 K-Means 分组阶段多核加速比的影响。左图固定总工作集，右图固定每核工作集，K 为 3。](figures/01-working-set.png)](figures/01-working-set.pdf)

2. 固定读写流量，通过扩大计算量达到理想scaling， 从相反的角度证明了memory bound 的存在。
[![固定 800 MB 输入，比较 2 至 6 个物理性能核在不同质心数 K 下的加速比与并行效率。](figures/02-intensity.png)](figures/02-intensity.pdf)

3. 用roofline 模型预测了memory bound 主导下的suboptimal scaling， core 1-3的超线性是正常， core 4-6几乎和实测结果一模一样， 非常惊喜。
[![K-Means 分组阶段的加速比。左图分别测量计算和只读耗时，右图对比经验上界与实测加速比。六核时两者分别为 3.86× 和 3.91×。](figures/03-stage1-bound.png)](figures/03-stage1-bound.pdf)
