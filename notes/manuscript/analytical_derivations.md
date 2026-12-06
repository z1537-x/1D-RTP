# 1D RTP 稳态与首达解析推导

本文完成 README 的 Milestone 1–2。无界整线给出活跃与静止分量的更新方程、变换、稳态和矩。首达覆盖半直线左吸收、有限区间双吸收及左吸收右反射，对两种方向协议给出显式存活变换和平均首达时间（MFPT）。时间包括静止等待，起点从活跃态出发。[模型约定](model_spec.md) · [项目 README](../README.md)

## 1. 静止期的联合核

方向顺序为 $(+1,-1)$。矩阵的行表示进入方向，列表示当前或退出方向。用 $\mathbf 1=(1,1)^\mathsf T$，并记对称、反对称投影为

$$
\Pi_+=\tfrac12\begin{pmatrix}1&1\\1&1\end{pmatrix},\qquad
\Pi_-=I-\Pi_+.
$$

设 $M_{\rm exit}(a)$ 是给定等待长度 $a$ 的退出方向矩阵，$M_{\rm ref}(a)$ 是在尚未退出时经历 $a$ 时间的方向矩阵。协议 A 有 $M_{\rm exit}=\Pi_++(1-2\eta)\Pi_-$、$M_{\rm ref}=I$。协议 B 两个矩阵均为 $\Pi_++e^{-2\gamma_{\rm ref}a}\Pi_-$。令

$$
h(s)=\int_0^\infty e^{-sa}\Pr(\tau>a)\,da=\frac{1-\widetilde W(s)}{s},\qquad s>0.
$$

把退出矩阵对同一个等待长度连同 Laplace 因子取平均，得到

$$
\begin{aligned}
B_A(s)&=\widetilde W(s)\bigl[\Pi_++(1-2\eta)\Pi_-\bigr],\\
B_B(s)&=\widetilde W(s)\Pi_++\widetilde W(s+2\gamma_{\rm ref})\Pi_-.
\end{aligned}
$$

两个矩阵都满足 $B(s)\mathbf 1=\widetilde W(s)\mathbf 1$。仍在静止期的方向占据核的变换 $R(s)=\int_0^\infty e^{-sa}\Pr(\tau>a)M_{\rm ref}(a)\,da$ 在 A 中为 $h(s)I$，在 B 中为 $h(s)\Pi_++h(s+2\gamma_{\rm ref})\Pi_-$。所有积分允许固定延迟的点质量。

## 2. Milestone 1 无界整线稳态与矩

### 活跃与静止的更新方程

记 $G(y,t)$ 为无重置整线 RTP 从位置 0 出发的方向分辨传播子，包含可能的弹道点质量。用行向量 $\mathbf P_{\rm act}(x,t)$ 和 $\mathbf P_{\rm ref}(t)$ 表示两个方向的活跃位置分布及静止概率，$\pi_0=(p_0,1-p_0)$。静止期进入通量 $\mathbf J$ 与退出通量 $\mathbf E$ 满足

$$
\begin{aligned}
\mathbf J(t)&=r\int_{\mathbb R}\mathbf P_{\rm act}(x,t)\,dx,\\
\mathbf E(t)&=\int_{[0,t]}\mathbf J(t-a)M_{\rm exit}(a)\,W(da),\\
\mathbf P_{\rm act}(x,t)&=e^{-rt}\pi_0G(x-x_0,t)
   +\int_0^t\mathbf E(t-a)e^{-ra}G(x-x_r,a)\,da,\\
\mathbf P_{\rm ref}(t)&=\int_0^t\mathbf J(t-a)\Pr(\tau>a)M_{\rm ref}(a)\,da.
\end{aligned}
$$

活跃项按最后一次静止退出分解，静止项按进入后仍在等待分解。取空间 Fourier 因子 $e^{ik(x-x_r)}$ 与时间 Laplace 变换。自由传播子的变换为

$$
\widehat G(k,z)=
\begin{pmatrix}z+\gamma-ikv&-\gamma\\-\gamma&z+\gamma+ikv\end{pmatrix}^{-1}.
$$

写 $B(s)=\widetilde W(s)\Pi_++w_-(s)\Pi_-$。由于 $\widetilde{\mathbf J}(s)=r\widehat{\mathbf P}_{\rm act}(0,s)$，按两个方向模态解得

$$
\begin{aligned}
\widetilde{\mathbf J}(s)&=r\left[\frac{\pi_0\Pi_+}{s+r-r\widetilde W(s)}
        +\frac{\pi_0\Pi_-}{s+r+2\gamma-rw_-(s)}\right],\\
\widehat{\mathbf P}_{\rm act}(k,s)&=\bigl[e^{ik(x_0-x_r)}\pi_0+\widetilde{\mathbf J}(s)B(s)\bigr]\widehat G(k,s+r),\\
\widetilde{\mathbf P}_{\rm ref}(s)&=\widetilde{\mathbf J}(s)R(s).
\end{aligned}
$$

总活跃概率的时间变换为 $\widetilde A(s)=[s+r-r\widetilde W(s)]^{-1}$，静止概率的变换为 $rh(s)\widetilde A(s)$，两者之和为 $1/s$。若 $p_0=1/2$，反对称模态消失，活跃与静止的位置概率在任意时刻都与方向记忆参数无关。

### 稳态分布与峰度

设 $r>0$、$\langle\tau\rangle<\infty$。一个周期的平均长度为 $1/r+\langle\tau\rangle$，由活跃期与静止期的平均占时得到

$$
A=\frac{1}{1+r\langle\tau\rangle},\qquad R_{\rm st}=\frac{r\langle\tau\rangle}{1+r\langle\tau\rangle}.
$$

周期起点的方向转移矩阵为 $[\Pi_++r\Pi_-/(r+2\gamma)]B(0)$。它的反对称特征值绝对值小于 1，周期方向平稳分布为 $(1/2,1/2)$。周期长度包含独立的指数活跃时长，因而非格点。对称模态适用有限均值更新定理。反对称模态的单周期有符号核的总变差至多为 $r/(r+2\gamma)<1$，所以各次卷积之和有有限总变差。再与随年龄衰减至零的活跃或静止占据核卷积，初态的反对称贡献趋于零。[概率论讲义，更新定理](https://rdlyons.pages.iu.edu/pdf/StochProc.pdf)

令 $y=x-x_r$，$p(y)$ 与 $d(y)$ 分别为两活跃方向密度之和、之差。以平稳通量 $rA$ 在 $y=0$ 对称注入，有

$$
0=-v d'(y)-r p(y)+rA\delta(y),\qquad 0=-v p'(y)-(r+2\gamma)d(y).
$$

消去 $d$ 后，$v^2 p''-r(r+2\gamma)p=-r(r+2\gamma)A\delta(y)$。取无穷远衰减解并匹配导数跳跃，得到

$$
\lambda_r=\frac{\sqrt{r(r+2\gamma)}}{v},\qquad
\boxed{P_{\rm st}(x)=R_{\rm st}\,\delta(x-x_r)+\frac{A\lambda_r}{2}e^{-\lambda_r|x-x_r|}}.
$$

两活跃方向密度为 $(p\pm d)/2$，其中 $d=-vp'/(r+2\gamma)$，两个静止方向各占 $R_{\rm st}/2$。积分给出连续部分质量 $A$，且 $A+R_{\rm st}=1$。均值为 $x_r$。对连续部分积分二阶、四阶矩，按 Pearson 定义取峰度，得到

$$
\boxed{\operatorname{Var}_{\rm st}(x)=\frac{2A}{\lambda_r^2},\qquad
\langle(x-x_r)^4\rangle_{\rm st}=\frac{24A}{\lambda_r^4},\qquad
\kappa=\frac{\langle(x-x_r)^4\rangle_{\rm st}}{\operatorname{Var}_{\rm st}(x)^2}=6(1+r\langle\tau\rangle).}
$$

### 无限均值重尾

若 $\Pr(\tau>t)\sim C t^{-\alpha}$，$0<\alpha<1$，则 $1-\widetilde W(s)\sim C\Gamma(1-\alpha)s^\alpha$。由活跃概率的精确变换和 Karamata Tauber 定理，累计活跃概率满足

$$
\int_0^t A(u)\,du\sim\frac{t^\alpha}{r C\,\Gamma(1-\alpha)\Gamma(1+\alpha)}.
$$

因此时间平均活跃份额以 $t^{\alpha-1}$ 衰减。单时刻的活跃概率也趋于零。它是周期更新测度与 $e^{-rt}$ 的卷积，指数函数直接 Riemann 可积，非格点无限均值更新定理给出的极限为零。由于剩余概率都位于 $x_r$，位置分布弱收敛到 $\delta(x-x_r)$。[Karamata 定理，式 (3.2)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3955396/) · [概率论讲义，更新定理](https://rdlyons.pages.iu.edu/pdf/StochProc.pdf)

## 3. Milestone 2 无重置首达

### 方向分辨的占据核

用 $T_0$ 表示无重置的吸收时间。以行表示初始方向 $i$、列表示末态方向 $j$，定义

$$
H_{ij}(x,z)=\int_0^\infty e^{-zt}\Pr_{x,i}(T_0>t,\sigma(t)=j)\,dt,\qquad z>0.
$$

因此 $\widetilde{\mathbf Q}_0(x,z)=H(x,z)\mathbf 1$。任取一列，后向方程为

$$
(z+\gamma)H_{+j}-v\partial_xH_{+j}-\gamma H_{-j}=\delta_{+j},\qquad
(z+\gamma)H_{-j}+v\partial_xH_{-j}-\gamma H_{+j}=\delta_{-j}.
$$

令 $a=\sqrt{z(z+2\gamma)}$、$k=a/v$、$b=\gamma/(z+\gamma+a)$。常数特解及齐次列向量为

$$
C=\frac{1}{z(z+2\gamma)}\begin{pmatrix}z+\gamma&\gamma\\\gamma&z+\gamma\end{pmatrix},\qquad
\ell(x)=e^{-kx}\binom{b}{1},\qquad f(x)=e^{-k(L-x)}\binom{1}{b}.
$$

在有限区间写 $H=C-\ell d_\ell-f d_f$，其中 $d_\ell,d_f$ 是行向量，$C_+,C_-$ 是 $C$ 的两行，$E=e^{-kL}$。左端吸收给出 $d_\ell+bE d_f=C_-$。

- **半直线左吸收。** 远端有界性只保留衰减模态，故 $H=C-\ell C_-$。
- **有限区间双吸收。** 右端给出 $bE d_\ell+d_f=C_+$，故

  $$
  d_\ell=\frac{C_--bE C_+}{1-b^2E^2},\qquad d_f=\frac{C_+-bE C_-}{1-b^2E^2}.
  $$

- **有限区间左吸收、右反射。** 匹配右端的两行，得到 $-E d_\ell+d_f=D_b$，其中 $D_b=(C_+-C_-)/(1-b)=(a+z)(1,-1)/[2z(z+2\gamma)]$。于是

  $$
  d_\ell=\frac{C_--bE D_b}{1+bE^2},\qquad d_f=\frac{D_b+E C_-}{1+bE^2}.
  $$

对每一行求和得到简洁的存活变换。令 $\mathbf F(x,z)$ 为无重置首达时间的 Laplace 变换列向量，则

$$
\boxed{\widetilde{\mathbf Q}_0(x,z)=\frac{\mathbf 1-\mathbf F(x,z)}{z}},\qquad
\mathbf F(x,z)=
\begin{cases}
\ell(x), & \text{半直线},\\
[\ell(x)+f(x)]/(1+bE), & \text{双吸收},\\
[\ell(x)+E f(x)]/(1+bE^2), & \text{左吸收、右反射}.
\end{cases}
$$

### 首达矩

有限区间内存在指数尾界。从任一活跃态出发，若 $2L/v$ 内无随机翻转，则在该时间窗内被吸收，右反射时允许一次碰壁反向。这个事件的概率至少为 $e^{-2\gamma L/v}$，所以各阶矩有限。令 $m_n^\pm=\mathbb E_{x,\pm}[T_0^n]$、$u_n=(m_n^++m_n^-)/2$、$d_n=(m_n^+-m_n^-)/2$。由生成元方程 $\mathcal L\mathbf m_n=-n\mathbf m_{n-1}$ 得

$$
d'_n=-nu_{n-1}/v,\qquad u'_n=(2\gamma d_n-nd_{n-1})/v,\qquad (u_0,d_0)=(1,0).
$$

积分常数由 $u_n(0)=d_n(0)$ 与右端的 $u_n(L)=-d_n(L)$（双吸收）或 $d_n(L)=0$（右反射）确定。代码用这个有限递推生成精确多项式，并检查了前四阶。首阶有闭式

$$
\boxed{\mathbf m_1(x)=\frac{1}{v}\binom{B-x}{x}+\frac{\gamma x(B-x)}{v^2}\mathbf 1,\qquad
B=\begin{cases}L,&\text{双吸收},\\2L,&\text{右反射}.\end{cases}}
$$

半直线的 $\widetilde Q_0^-(x,z)=[1-e^{-x\sqrt{z(z+2\gamma)}/v}]/z$ 随 $z\downarrow0$ 发散为 $z^{-1/2}$，且 $\widetilde Q_0^+\ge\widetilde Q_0^-$，所以任一方向的无重置平均首达时间均发散。

## 4. Milestone 2 含重置与静止等待的首达

### 首次重置更新与显式逆矩阵

置 $z=s+r$。在第一次重置前吸收会终止过程。存活至首次重置、且重置前方向为 $j$ 的折扣核为 $rH_{ij}(x_0,z)$。重置后的存活来自两种情形，仍在等待时积分为 $h(s)$，等待结束后从 $x_r$ 继续时按 $B(s)$ 混合方向。因此

$$
\widetilde{\mathbf Q}_r(x_0,s)=\widetilde{\mathbf Q}_0(x_0,z)+rH(x_0,z)\bigl[h(s)\mathbf 1+B(s)\widetilde{\mathbf Q}_r(x_r,s)\bigr].
$$

设 $K=rH(x_r,z)B(s)$，$a_i=(1+rh(s))\widetilde Q_0^i(x_r,z)$。在 $x_r$ 得 $(I-K)\widetilde{\mathbf Q}_r(x_r,s)=(a_+,a_-)^\mathsf T$。显式解为

$$
\boxed{
\begin{aligned}
\Delta&=(1-K_{++})(1-K_{--})-K_{+-}K_{-+},\\
\widetilde Q_r^+(x_r,s)&=\frac{(1-K_{--})a_+ + K_{+-}a_-}{\Delta},\\
\widetilde Q_r^-(x_r,s)&=\frac{K_{-+}a_+ + (1-K_{++})a_-}{\Delta}.
\end{aligned}}
$$

对任意 $x_0$ 回代首次重置式即得闭式。初始正向概率为 $p_0$ 时按 $(p_0,1-p_0)$ 加权。

### 概率界和 MFPT

对 $s>0$，$K$ 非负，行和至多 $r\widetilde W(s)/(s+r)<1$，包括零等待情形。定义 $g_i=1-K_{i+}-K_{i-}>0$，则 $\Delta=g_+g_-+g_+K_{-+}+g_-K_{+-}>0$，逆矩阵非负。取 $\mathbf 1/s$ 作更新方程的上解，因为

$$
(1+rh)\widetilde{\mathbf Q}_0+rH B\mathbf 1/s
= (1+r/s)\widetilde{\mathbf Q}_0\le \mathbf 1/s.
$$

因此 $0\le\widetilde Q_r^\pm\le1/s$，在任意 $x_0$ 回代仍满足该界。对 $r>0$，$rH(x_r,r)\mathbf 1=\mathbf 1-\mathbf F(x_r,r)$，每个方向都有正概率在首次重置前吸收，故在 $s=0$ 仍有严格的行和亏损。有限等待均值时 $h(0^+)=\langle\tau\rangle$，从而

$$
\boxed{
\begin{aligned}
\mathbf T_r(x_r)&=(1+r\langle\tau\rangle)\bigl[I-rH(x_r,r)B(0)\bigr]^{-1}\widetilde{\mathbf Q}_0(x_r,r),\\
\mathbf T_r(x_0)&=(1+r\langle\tau\rangle)\widetilde{\mathbf Q}_0(x_0,r)+rH(x_0,r)B(0)\mathbf T_r(x_r).
\end{aligned}}
$$

逆矩阵使用上面的 $\Delta$ 表达式。协议 A 的 MFPT 只通过均值依赖 $W$。协议 B 还通过 $\widetilde W(2\gamma_{\rm ref})$ 依赖等待分布。若等待均值无限，任意内部初态在吸收前进入一次静止期的概率为正，该次等待已使 $r>0$ 的 MFPT 发散。

### 半直线最优率存在且一般可不唯一

有限等待均值下，MFPT 关于 $r>0$ 连续。$r\downarrow0$ 时首次活跃段的平均占时 $\widetilde Q_0^\pm(x_0,r)$ 已趋于无穷。$r\to\infty$ 时，从 $x_r$ 到目标至少耗时 $x_r/v$，故每个活跃段在下一次重置前成功的概率至多 $e^{-rx_r/v}$。每段的平均活跃耗时至少为 $(1-e^{-rx_r/v})/r$。乘以所需段数的下界和首次进入重置的概率下界，得到

$$
\langle T\rangle_r\ \ge\ (1-e^{-rx_0/v})\frac{e^{rx_r/v}-1}{r}\ \longrightarrow\ \infty.
$$

所以至少有一个正的全局最优率。下面给出一般初态下至少有两个全局最优率的反例。

记 $u=\sqrt{r/(r+2\gamma)}$、$a=\sqrt{r(r+2\gamma)}$，$m$ 为 $B(0)$ 的反对称特征值，即 A 的 $1-2\eta$ 或 B 的 $\widetilde W(2\gamma_{\rm ref})$。用半直线核写 $\mathbf T_r(x)=c-\ell(x)c_-$，其中 $c$ 为常数特解，$c_-$ 为其负方向分量。常数特解的对称模态给出 $c_-=(1/r+\langle\tau\rangle)(1+u)e^{a x_r/v}$，反对称模态给出 $c_+-c_-=(1/r+\langle\tau\rangle)2mu^3/(1-mu^2)$。代回并按初始方向概率加权，得到

$$
\langle T\rangle_r=(1/r+\langle\tau\rangle)
\left[(1+u)e^{a x_r/v}-[1+(1-2p_0)u]e^{a(x_r-x_0)/v}
+\frac{2p_0mu^3}{1-mu^2}\right].
$$

取 $v=\gamma=x_0=1$、$x_r=10^{-4}$、$p_0=1$、协议 A 的 $\eta=1$，等待为常数 $d=\langle\tau\rangle$。记上述方括号为 $S(u)$。对所有 $0<u<1$ 有 $S(u)\ge2u/(1+u^2)$。选分界 $u_b=1/2$ 和比较点 $u_l=1/10$、$u_h=19/20$。

- 用 $e>5/2$ 和 $e^t\le1/(1-t)$（$0\le t<1$）得到 $S(u_b)>11/10>S(u_h)$。因 $r(u_h)>r(u_b)$，任意 $d\ge0$ 下 $u_h$ 都优于分界点。
- 在 $d=0$ 时，$u\le u_b$ 的 MFPT 至少为 $(1-u^2)/[u(1+u^2)]\ge6/5$。$u_h$ 的 MFPT 小于 $(11/10)/r(u_h)<6/5$。
- 在 $d=50$ 时，$u\ge u_b$ 的 MFPT 至少为 $50\times(4/5)=40$。用 $1-e^{-t}\le t$ 得 $S(u_l)<2/5$，故 $u_l$ 的 MFPT 小于 $(50+1/r(u_l))\,2/5<40$。

两个区间各自的最小 MFPT 随 $d$ 连续，因为在 $d\in[0,50]$ 上两端发散可由 $d=0$ 的曲线一致控制。两个最小值由右支占优变为左支占优，故在某个 $0<d<50$ 时相等。分界点始终被 $u_h$ 严格压过，因此这时存在两个不同的正全局最优率。此反例使用 $x_0\ne x_r$ 和固定初始方向，属于 README 所定义的半直线参数域。

## 5. 基准还原与复现

1. **零等待。** $h(s)=0$，A 保留方向矩阵，B 在固定 $\gamma_{\rm ref}$ 下退化为 A 的 $\eta=0$。无界密度退化为纯 Laplace 密度。半直线的 $H$ 与 Evans–Majumdar 2018 的式 (80)–(83) 逐项相同，方向指标顺序转置后，更新解与其无等待更新方程等价。[Evans 与 Majumdar 2018](https://arxiv.org/html/1808.06450)
2. **扩散极限。** 固定 $v^2/(2\gamma)=D$，有 $k\to\sqrt{z/D}$、$b\to1$、$C\to\Pi_+/z$、$D_b\to0$。三种边界的占据核均化为 $H(x,z)\to q_D(x,z)\Pi_+$，其中 $q_D$ 是相应布朗几何的无重置存活变换。于是含等待的存活变换化为 $(1+rh)q_D(x_0,s+r)/[1-r\widetilde W(s)q_D(x_r,s+r)]$。有限区间双吸收进一步取零等待且 $x_0=x_r$，得到 Pal–Prasad 的区间公式。整线的逆长度趋于 $\sqrt{r/D}$，点质量不变。[Evans 与 Majumdar 2019](https://arxiv.org/html/1809.01551) · [Pal 与 Prasad 2019，区间首达](https://doi.org/10.1103/PhysRevE.99.032123)
3. **零重置。** 对 $s>0$，更新项随 $r\downarrow0$ 消失，核的参数 $s+r\to s$。有限区间的 $H$ 在 $z=0$ 存在有限极限，故 MFPT 恢复无重置首阶矩。半直线恢复无限 MFPT。无界整线在有限时间恢复自由 RTP，稳态连续部分在 $r\downarrow0$ 展宽，$r=0$ 的自由过程没有归一化的位置稳态。
4. **概率守恒。** 归一化、瞬态总概率、后向边界残差、更新方程残差、行列式正性与存活概率上下界均按前文检验。

实现见 [`ness.py`](../symbolic/ness.py)、[`rtp_free.py`](../symbolic/rtp_free.py) 和 [`renewal_solver.py`](../symbolic/renewal_solver.py)。在项目根目录用 SymPy 与 pytest 运行 `python -m pytest -q symbolic/test_limits.py`。推导中的公式以 LaTeX 源码保存在本文中。
