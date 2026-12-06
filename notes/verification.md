# 第 4 阶段符号检验与 Lean 形式化

符号检验覆盖 README 的四类基准。Lean 将前两阶段给出的随机过程公式写成实数代数命题，证明更新系统、微弱重置判据、方向记忆单调性和三临界条件。符号输入和形式化的对应关系可用导出脚本逐项重算。[项目要求](../README.md) · [首达推导](analytical_derivations.md) · [相变推导](phase_transitions.md)

42 项 pytest 检验通过，Lean 4.24.0 的 `lake build` 通过。`#print axioms` 审计了 38 条形式化结论，依赖限于 `propext`、`Classical.choice` 和 `Quot.sound`。两份导出文件与当前符号输入一致。

## SymPy 检验

| 目标 | 检验内容 |
| --- | --- |
| 零等待 | 固定、指数、二阶 Erlang 的平均等待趋零时，等待占据项消失，A 保留给定翻转率，B 在固定静止翻转率下保留方向。稳态密度、半直线方向分辨核与零等待更新式逐项对照 RTP 基准。 |
| 扩散极限 | 固定 $D=v^2/(2\gamma)$，三种首达几何的方向分辨核退化为对应布朗存活核。验证含等待标量更新、布朗区间 MFPT 和零等待双吸收的重置阈值。 |
| 零重置 | 核对 $r=0$ 的首达分支，并用实际双曲函数闭式检查两种有限区间的 $r\downarrow0$ 占据核等于后向 Poisson 解。半直线零重置 MFPT 发散。 |
| 守恒与概率界 | 精确积分稳态连续质量和各阶矩，验证点质量、瞬态总概率和更新上解。Lean 同时检查更新后得到的 $0\le\widetilde Q_r^\pm\le 1/s$。 |
| 相变代数 | 对独立的截断级数验证 $c_1,c_2,c_3$，对照经典 $\mathrm{CV}^2$ 判据、等待包络、方向导数、共存线和正率失稳线。复核五组三临界根和全率区间证书。 |

变换的记号与方向顺序见两篇基准论文。区间扩散对照使用匹配的吸收边界及初始和重置位置。[Evans 与 Majumdar 的 RTP 基准](https://arxiv.org/abs/1808.06450) · [带等待的重置基准](https://arxiv.org/abs/1809.01551) · [Pal 与 Prasad 的区间首达基准](https://doi.org/10.1103/PhysRevE.99.032123)

## Lean 定理

| 模块 | 已验证的命题 |
| --- | --- |
| [RenewalMatrix](../formal/RtpResetting/RenewalMatrix.lean) | 对非负、行和严格小于 1 的继续核，更新矩阵的行列式严格为正，Cramer 解存在且唯一。物理拉普拉斯行界给出 $0\le\widetilde Q_r^\pm\le1/s$，包括任意域内起点的首次重置回代。$s=0$ 时，以重置前吸收概率严格为正给出的行差保证 MFPT 系统可解。 |
| [RestartCriterion](../formal/RtpResetting/RestartCriterion.lean) | $T_0>0$ 时，$c_1<0$ 当且仅当 $\mathrm{CV}^2$ 严格超过含等待与方向耦合的阈值。零等待、零方向修正恢复经典阈值。消去平均等待后，$c_1=c_2=0$ 和 $c_3>0$ 化为精确的代数等式与不等式。 |
| [Dominance](../formal/RtpResetting/Dominance.lean) | 证明方向基底与均值、差值基底的行列式和 MFPT 一致。有限区间 MFPT 的有限差分按 $BC$ 决定符号，包括双吸收的严格优劣与反射边界的符号换向。半直线初始正向概率为正时，随机化严格优于方向保持。固定负向初态时 MFPT 对记忆参数不变。 |
| [Tricritical](../formal/RtpResetting/Tricritical.lean) | 证明三阶展开的连续与三临界最优率关系、一阶共存的全局因式分解、共存两侧的优劣，以及共存和正率失稳线的系数顺序。 |
| [TricriticalSlices](../formal/RtpResetting/TricriticalSlices.lean) | 五个实际参数切片均存在具有正等待成本的根，满足 $c_1=c_2=0$、$c_3>0$。每个切片包含由 SymPy 导出的精确有理多项式。Lean 以端点异号和中值定理证明根存在，并用全区间系数界证明等待成本和三阶项为正。 |

切片中的位置写成隔离区间左端加区间长度乘 $t\in[0,1]$。符号脚本核对每个区间恰有一个根。完整 MFPT 在所有正重置率上的全局比较仍由[第 3 阶段的区间证书](../symbolic/phase_certificate.py)给出。

## 复现

从项目根目录运行以下命令。Python 检验需要 SymPy、pytest、NumPy 和 mpmath。`--check` 核对两个导出文件与当前符号输入逐字一致。

```text
python -m pytest -q symbolic
python -m symbolic.export_verification --check
```

Lean 项目位于 `formal/`，固定使用 Lean 4.24.0 和对应的 Mathlib 提交。[Lean 工具链](../formal/lean-toolchain) · [Lake 配置](../formal/lakefile.lean) · [依赖锁定](../formal/lake-manifest.json)

```text
cd formal
lake exe cache get Mathlib.Data.Real.Basic Mathlib.Tactic.FieldSimp Mathlib.Tactic.Linarith Mathlib.Tactic.Ring Mathlib.Tactic.NormNum Mathlib.Topology.Order.IntermediateValue Mathlib.Topology.Instances.Real.Lemmas
lake build
```

[论文公式 LaTeX](verified_formulas.tex) 已在含 `amsmath` 的最小文章中通过 Tectonic 编译，可用 `\input` 纳入手稿。运行 `python -m symbolic.export_verification` 可重新生成公式和 Lean 切片。
