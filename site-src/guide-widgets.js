// Additional Chapter-Specific Interactive Labs for the Visual Interactive Guide (/guide/)
(function () {
  function fmtUs(sec) {
    const us = sec * 1e6;
    if (us < 1000) return `${us.toFixed(0)} µs`;
    if (us < 1e6) return `${(us / 1000).toFixed(2)} ms`;
    return `${sec.toFixed(2)} s`;
  }

  const GUIDE_WIDGETS = {
    // --------------------------------------------------------
    // Part 0: Pain-Point Diagnostic Router
    // --------------------------------------------------------
    'guide-scale-quiz'(el) {
      const CASES = [
        {
          q: '我的 GPU/TPU 利用率（MFU）只有 15%，跑得很慢',
          why: '大概率落在了 Roofline 左侧的通信/显存受限区（Batch 太小、张量并行跨卡太多，或 Host 数据供给卡顿）。',
          formula: 'B_local > I_hw (TPU ~240, H100 ~295)',
          links: [{ t: 'Part 1 · 屋顶线', u: 'roofline/' }, { t: 'Part 9 · XProf 剖析', u: 'profiling/' }]
        },
        {
          q: '训练 70B 大模型直接显存爆炸（OOM）',
          why: 'AdamW 全量训练状态约占 16 字节/参数（70B ≈ 1.12 TB），纯数据并行每卡复制一份必然 OOM，必须用 FSDP + TP 混合切分并配合激活重计算。',
          formula: 'X_opt = √((B/F) · (M_X/M_Y) · N)',
          links: [{ t: 'Part 5 · 训练并行', u: 'training/' }, { t: 'Part 6 · LLaMA 3 实战', u: 'applied-training/' }]
        },
        {
          q: '大模型推理吐字（Decode）太慢，加并发反而延迟飙升',
          why: 'Decode 阶段每步只算 1 个 token，权重和 KV Cache 搬运受限于 HBM 带宽；而 KV Cache 跨用户零复用，长上下文下迅速吃光显存与带宽。',
          formula: 'TPOT ≈ (Weight_Bytes + KV_Bytes) / HBM_BW',
          links: [{ t: 'Part 7 · 推理原理', u: 'inference/' }, { t: 'Part 8 · 部署 LLaMA 3', u: 'applied-inference/' }]
        },
        {
          q: '搞不清 AllGather / ReduceScatter / AllReduce 到底怎么选',
          why: '记住矩阵乘法 A[I,J]·B[J,K] 的 4 种分片规则：收缩维 J 被单边切就 AllGather，双边同切就 AllReduce/ReduceScatter，非收缩维切则零通信！',
          formula: 'T_AG = T_RS ≈ Bytes / (2·W_ici)',
          links: [{ t: 'Part 3 · 分片矩阵乘', u: 'sharding/' }, { t: 'Part 10 · JAX 实战', u: 'jax-stuff/' }]
        },
        {
          q: '想对比 NVIDIA H100/B200 与 Google TPU v5p/v6e 选型',
          why: '单卡 Roofline 拐点相近（240–560），核心差异在集群互联拓扑：TPU 是 2D/3D Torus 直连 ICI，GPU 是节点内全互联 NVLink + 跨节点胖树 InfiniBand。',
          formula: 'NVLink4 (450GB/s) vs ICI (45–90GB/s/轴)',
          links: [{ t: 'Part 2 · TPU 架构', u: 'tpus/' }, { t: 'Part 12 · GPU 深度解析', u: 'gpus/' }]
        }
      ];
      let idx = 0;
      function render() {
        const c = CASES[idx];
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">互动诊断 · 你现在最想解决哪个大模型扩展难题？</div>
          </div>
          <div class="w-btn-group" style="margin-bottom:0.85rem;">
            ${CASES.map((it, i) => `<button type="button" class="w-btn ${i === idx ? 'active' : ''}" data-i="${i}">${it.q}</button>`).join('')}
          </div>
          <div style="background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:0.85rem 1rem;">
            <div style="font-size:0.86rem;margin-bottom:0.45rem;"><strong>核心诊断：</strong>${c.why}</div>
            <div style="font-family:monospace;font-size:0.82rem;color:var(--primary);background:var(--primary-soft);display:inline-block;padding:0.2rem 0.55rem;border-radius:5px;margin-bottom:0.65rem;">关键公式：${c.formula}</div>
            <div style="display:flex;flex-wrap:wrap;gap:0.5rem;">
              ${c.links.map(l => `<a href="${l.u}" class="w-btn active" style="text-decoration:none;">直达 ${l.t} →</a>`).join('')}
            </div>
          </div>
        `;
        el.querySelectorAll('[data-i]').forEach(b => b.addEventListener('click', () => { idx = +b.dataset.i; render(); }));
      }
      render();
    },

    // --------------------------------------------------------
    // Part 1: Question 3 Dual Curve Probe (4096 vs 1024)
    // --------------------------------------------------------
    'roofline-q3'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互探针 · Question 3：为什么小矩阵（D=F=1024）需要近 2 倍 Batch 才登顶？</div>
          <span class="w-badge" style="background:var(--primary-soft);color:var(--primary);" data-readout></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>拖动探针 Batch Size B</span><span class="w-val" data-vb>140</span></span><input type="range" min="1" max="512" value="140" data-b /></label>
        </div>
        <div class="w-svg-wrap"><svg viewBox="0 0 680 225" data-svg></svg></div>
        <div class="w-note">W8A16（TPU v5e）下：D=F=4096 在 <strong>B ≈ 136</strong> 即吃满 197 TF/s；而 D=F=1024 因为激活读写 <code>2BD + 2BF</code> 相对权重 <code>DF</code> 不可忽略，拖到 <strong>B ≈ 226</strong> 才吃满！</div>
      `;
      const bEl = el.querySelector('[data-b]'), vb = el.querySelector('[data-vb]'), ro = el.querySelector('[data-readout]'), svg = el.querySelector('[data-svg]');
      const perf = (B, D) => {
        const fl = 2 * B * D * D;
        const tm = fl / 1.97e14, tc = (4 * B * D + D * D) / 8.2e11;
        return (fl / Math.max(tm, tc)) / 1e12;
      };
      function draw() {
        const B = +bEl.value; vb.textContent = B;
        const p1 = perf(B, 4096), p2 = perf(B, 1024);
        ro.textContent = `4096: ${p1.toFixed(1)} TF ｜ 1024: ${p2.toFixed(1)} TF`;
        const W = 680, H = 225, mL = 54, mR = 20, mT = 18, mB = 36, pW = W - mL - mR, pH = H - mT - mB;
        const xs = b => mL + (b / 512) * pW, ys = p => mT + pH - (p / 220) * pH;
        let a = '', b = '', grid = '';
        for (let k = 1; k <= 512; k += 2) { a += `${xs(k).toFixed(1)},${ys(perf(k, 4096)).toFixed(1)} `; b += `${xs(k).toFixed(1)},${ys(perf(k, 1024)).toFixed(1)} `; }
        for (const t of [0, 100, 200, 300, 400, 500]) grid += `<line x1="${xs(t)}" y1="${mT}" x2="${xs(t)}" y2="${mT + pH}" stroke="var(--border)" stroke-dasharray="2,3"/><text x="${xs(t)}" y="${mT + pH + 16}" text-anchor="middle" font-size="12" fill="var(--text-muted)">${t}</text>`;
        for (const t of [0, 50, 100, 150, 197]) grid += `<line x1="${mL}" y1="${ys(t)}" x2="${mL + pW}" y2="${ys(t)}" stroke="var(--border)" stroke-dasharray="2,3"/><text x="${mL - 8}" y="${ys(t) + 4}" text-anchor="end" font-size="12" fill="var(--text-muted)">${t}</text>`;
        svg.innerHTML = `
          ${grid}
          <line x1="${mL}" y1="${mT}" x2="${mL}" y2="${mT + pH}" stroke="var(--border)" stroke-width="1.2"/>
          <line x1="${mL}" y1="${mT + pH}" x2="${mL + pW}" y2="${mT + pH}" stroke="var(--border)" stroke-width="1.2"/>
          <text x="${mL + pW / 2}" y="${H - 4}" text-anchor="middle" font-size="12" fill="var(--text-muted)">Batch Size B</text>
          <text x="14" y="${mT + pH / 2}" text-anchor="middle" font-size="12" fill="var(--text-muted)" transform="rotate(-90 14 ${mT + pH / 2})">TF/s</text>
          <polyline points="${a}" fill="none" stroke="var(--primary)" stroke-width="2.6"/>
          <polyline points="${b}" fill="none" stroke="var(--warning)" stroke-width="2.6"/>
          <line x1="${xs(B)}" y1="${mT}" x2="${xs(B)}" y2="${mT + pH}" stroke="var(--text-muted)" stroke-dasharray="3,3"/>
          <circle cx="${xs(B)}" cy="${ys(p1)}" r="5" fill="var(--primary)" stroke="var(--bg)" stroke-width="1.5"/>
          <circle cx="${xs(B)}" cy="${ys(p2)}" r="5" fill="var(--warning)" stroke="var(--bg)" stroke-width="1.5"/>
          <text x="${mL + pW - 10}" y="${mT + pH - 28}" text-anchor="end" font-size="12" fill="var(--primary)">── D=F=4096 (临界≈136)</text>
          <text x="${mL + pW - 10}" y="${mT + pH - 12}" text-anchor="end" font-size="12" fill="var(--warning)">── D=F=1024 (临界≈226)</text>
        `;
      }
      bEl.addEventListener('input', draw); draw();
    },

    // --------------------------------------------------------
    // Part 2A: Clickable TPU Chip Architecture Explorer
    // --------------------------------------------------------
    'tpu-internals'(el) {
      const BLOCKS = {
        mxu:  { name: 'MXU（矩阵乘法单元）', tag: '核心算力', color: 'var(--primary)', spec: '128×128（v6e 为 256×256）脉动阵列 · 每核 4 个 MXU', desc: '专门执行 bf16/int8/fp8 矩阵乘加（fp32 累加）。像一条超级流水线，每 8 个周期就能吐出一次 [8,128]×[128,128] 乘积。如果张量维度不是 128 的倍数，会被自动填充（Padding），白白浪费算力！' },
        vpu:  { name: 'VPU（向量处理单元）', tag: '逐元素运算', color: 'var(--success)', spec: '8×128 向量流水线 · 处理 ReLU / LayerNorm / Softmax / 加法', desc: '负责除矩阵乘法外的所有通用向量计算和归约（Sum/Max）。峰值算力比 MXU 低得多（约 1/30），因此尽量不要让 VPU 成为瓶颈。' },
        vmem: { name: 'VMEM（片上向量暂存器）', tag: '极速片上 SRAM', color: 'var(--warning)', spec: '约 16–128 MiB/核 · 带宽比 HBM 高 20× 以上', desc: '紧贴 MXU/VPU 的软件显式管理高速缓存（类似 GPU SMEM，但大得多）。HBM 里的数据必须先搬到 VMEM 才能送入计算核；把小激活或 KV 块留在 VMEM 里复用（算子融合/FlashAttention）是提速关键！' },
        hbm:  { name: 'HBM（高带宽主显存）', tag: '大容量主存', color: 'var(--danger)', spec: '16 GB (v5e) ~ 95 GB (v5p) · 带宽 0.82 ~ 2.76 TB/s', desc: '存放模型权重、优化器状态和 KV Cache 的大仓库。容量大但带宽远低于 VMEM，绝大多数 Memory-Bound 瓶颈都卡在 HBM → VMEM 这条独木桥上。' },
        ici:  { name: 'ICI（片间高速互联）', tag: '2D/3D Torus', color: 'var(--primary)', spec: '45–90 GB/s 单向/链路 · 每卡 4 或 6 条直连链路', desc: 'TPU 独门绝技：芯片之间直接用光/铜缆连成 2D 或 3D 环面（Torus），无需昂贵的中转交换机，通过光路开关（OCS）可灵活重构数千颗芯片的 Slice！' }
      };
      let cur = 'mxu';
      function render() {
        const b = BLOCKS[cur];
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互解剖 · 点击 TPU 芯片内部模块，查看分工与带宽层级</div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:0.5rem;margin-bottom:0.85rem;">
            ${Object.entries(BLOCKS).map(([k, v]) => `
              <button type="button" data-k="${k}" style="padding:0.65rem 0.5rem;border-radius:8px;cursor:pointer;text-align:center;border:2px solid ${k === cur ? v.color : 'var(--border)'};background:${k === cur ? 'var(--primary-soft)' : 'var(--bg)'};color:var(--text);">
                <div style="font-weight:700;font-size:0.84rem;">${k.toUpperCase()}</div>
                <div style="font-size:0.72rem;color:var(--text-muted);margin-top:2px;">${v.tag}</div>
              </button>
            `).join('')}
          </div>
          <div style="background:var(--bg);border:1px solid var(--border);border-left:4px solid ${b.color};border-radius:8px;padding:0.85rem 1rem;">
            <div style="font-weight:700;font-size:0.95rem;margin-bottom:0.25rem;">${b.name}</div>
            <div style="font-family:monospace;font-size:0.8rem;color:${b.color};margin-bottom:0.45rem;">${b.spec}</div>
            <div style="font-size:0.84rem;color:var(--text-muted);line-height:1.6;">${b.desc}</div>
          </div>
        `;
        el.querySelectorAll('[data-k]').forEach(btn => btn.addEventListener('click', () => { cur = btn.dataset.k; render(); }));
      }
      render();
    },

    // --------------------------------------------------------
    // Part 2B: 4x4 Weight-Stationary Systolic Array Stepper
    // --------------------------------------------------------
    'systolic-sim'(el) {
      let step = 0;
      const MAX_STEP = 10;
      const N = 4;
      function render() {
        let cells = '';
        for (let r = 0; r < N; r++) {
          for (let c = 0; c < N; c++) {
            // Wavefront reaches cell (r, c) at cycle t = r + c + 1..r+c+4 (for 4 input rows)
            const activeBatch = step - (r + c);
            const active = activeBatch >= 1 && activeBatch <= 4;
            const done = activeBatch > 4;
            const bg = active ? 'var(--primary-soft)' : (done ? 'var(--success-soft)' : 'var(--bg)');
            const bd = active ? 'var(--primary)' : (done ? 'var(--success)' : 'var(--border)');
            cells += `
              <div style="border:2px solid ${bd};background:${bg};border-radius:7px;padding:0.4rem;text-align:center;font-family:monospace;font-size:0.74rem;">
                <div style="color:var(--text-muted);">W[${r},${c}]</div>
                <div style="font-weight:700;margin-top:2px;color:${active ? 'var(--primary)' : (done ? 'var(--success)' : 'var(--text-muted)')};">
                  ${active ? `x${activeBatch - 1}[${r}]·W` : (done ? '✓ 完成' : '等待波前')}
                </div>
              </div>
            `;
          }
        }
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互演示 · 4×4 权重驻留脉动阵列（Systolic Array）时钟波前</div>
            <div class="w-btn-group">
              <button type="button" class="w-btn" data-act="prev">← 上一周期</button>
              <button type="button" class="w-btn active" data-act="next">下一周期 → (t=${step})</button>
              <button type="button" class="w-btn" data-act="reset">重置</button>
            </div>
          </div>
          <div style="font-size:0.8rem;color:var(--text-muted);margin-bottom:0.65rem;">
            权重 <code>W[r,c]</code> 预先固定在格子里不动；激活向量从<strong>左侧</strong>错峰流入向右传，局部和向<strong>下方</strong>累加输出：
          </div>
          <div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:0.45rem;">${cells}</div>
          <div class="w-note">当前周期 <strong>t = ${step} / ${MAX_STEP}</strong>：注意对角线波前（r+c 相同）同步点亮！这就是为什么矩阵乘法一旦填满流水线，每个周期就能做 N² 次乘加且几乎不需要反复访问 VMEM。</div>
        `;
        el.querySelector('[data-act="prev"]').addEventListener('click', () => { step = Math.max(0, step - 1); render(); });
        el.querySelector('[data-act="next"]').addEventListener('click', () => { step = step >= MAX_STEP ? 0 : step + 1; render(); });
        el.querySelector('[data-act="reset"]').addEventListener('click', () => { step = 0; render(); });
      }
      render();
    },

    // --------------------------------------------------------
    // Part 3: 4-Case Sharded Matmul Interactive Decision Matrix
    // --------------------------------------------------------
    'sharding-cases'(el) {
      const CASES = [
        {
          id: 'c1', label: 'Case 1: 仅切输入外维',
          eq: 'A[I_X, J] · B[J, K] → C[I_X, K]',
          comm: '无需任何通信（0 Bytes）！',
          color: 'var(--success)',
          cost: 'T_comms = 0',
          why: '收缩维 J 在两矩阵上都完整保存在本地！每张卡独立算自己那几行（相当于纯数据并行前向传播）。'
        },
        {
          id: 'c2', label: 'Case 2: 单边切收缩维',
          eq: 'A[I, J_X] · B[J, K] → C[I, K]',
          comm: '先 AllGather(A) 拼回完整 J 维',
          color: 'var(--warning)',
          cost: 'T_comms ≈ sizeof(A) / (2 · W_ici)',
          why: 'A 的收缩维 J 被切散了，但 B 没有切。必须先 AllGather 把 A 的 J 维补齐，才能在本地做乘法（FSDP 权重聚合就是这个模式！）。'
        },
        {
          id: 'c3', label: 'Case 3: 双边同切收缩维',
          eq: 'A[I, J_X] · B[J_X, K] → C[I, K] (或 C[I, K_X])',
          comm: '本地乘完后做 AllReduce（或 ReduceScatter）',
          color: 'var(--danger)',
          cost: 'AllReduce: 2·sizeof(C)/(2W) ｜ ReduceScatter: sizeof(C)/(2W)',
          why: '每张卡各自算出局部和，必须跨卡相加！若下游希望结果也被切分，用 ReduceScatter 可直接省一半通信（张量并行第二层就是这样！）。'
        },
        {
          id: 'c4', label: 'Case 4: 两矩阵按不同轴切外维',
          eq: 'A[I_X, J] · B[J, K_Y] → C[I_X, K_Y]',
          comm: '零通信（2D 网格天然完美并行）！',
          color: 'var(--success)',
          cost: 'T_comms = 0（结果天然 2D 分片）',
          why: 'X 轴切行、Y 轴切列，收缩维 J 未被切分，2D 网格上每张卡刚好算出结果矩阵对应的那一块！'
        }
      ];
      let cur = 'c1';
      function render() {
        const c = CASES.find(x => x.id === cur);
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互速查 · 分片矩阵乘法 4 大经典情形判定器</div>
          </div>
          <div class="w-btn-group" style="margin-bottom:0.85rem;">
            ${CASES.map(x => `<button type="button" class="w-btn ${x.id === cur ? 'active' : ''}" data-c="${x.id}">${x.label}</button>`).join('')}
          </div>
          <div style="background:var(--bg);border:1px solid var(--border);border-left:4px solid ${c.color};border-radius:8px;padding:0.9rem 1rem;">
            <div style="font-family:monospace;font-size:0.95rem;font-weight:700;margin-bottom:0.45rem;">${c.eq}</div>
            <div style="font-size:0.86rem;margin-bottom:0.35rem;"><strong>触发通信：</strong><span style="color:${c.color};font-weight:700;">${c.comm}</span></div>
            <div style="font-family:monospace;font-size:0.8rem;color:var(--text-muted);margin-bottom:0.45rem;">通信耗时：${c.cost}</div>
            <div style="font-size:0.84rem;color:var(--text-muted);line-height:1.6;">${c.why}</div>
          </div>
        `;
        el.querySelectorAll('[data-c]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.c; render(); }));
      }
      render();
    },

    // --------------------------------------------------------
    // Part 4: GQA/MQA & FlashAttention HBM Traffic Lab
    // --------------------------------------------------------
    'gqa-flash-lab'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互演示 · MHA / GQA / MQA 省显存效果 &amp; FlashAttention 访存对比</div>
          <div class="w-btn-group">
            <button type="button" class="w-btn" data-g="64">MHA (K=64)</button>
            <button type="button" class="w-btn active" data-g="8">GQA (K=8, LLaMA-3)</button>
            <button type="button" class="w-btn" data-g="1">MQA (K=1)</button>
          </div>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>序列长度 S</span><span class="w-val" data-vs>8192</span></span><input type="range" min="1024" max="65536" step="1024" value="8192" data-s /></label>
          <label class="w-field"><span class="w-field-row"><span>并发序列数 B</span><span class="w-val" data-vb>16</span></span><input type="range" min="1" max="128" step="1" value="16" data-b /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
        <div class="w-note" data-note></div>
      `;
      let K = 8;
      const sEl = el.querySelector('[data-s]'), bEl = el.querySelector('[data-b]');
      const vs = el.querySelector('[data-vs]'), vb = el.querySelector('[data-vb]');
      const kpis = el.querySelector('[data-kpis]'), note = el.querySelector('[data-note]');
      function draw() {
        const S = +sEl.value, B = +bEl.value, L = 80, N = 64, H = 128;
        vs.textContent = S.toLocaleString(); vb.textContent = B;
        const kvMhaGB = (2 * B * S * L * N * H * 2) / 1e9;
        const kvCurGB = (2 * B * S * L * K * H * 2) / 1e9;
        // Standard attention materializes [B, N, S, S] in bf16 per layer
        const stdAttnGB = (B * N * S * S * 2) / 1e9;
        // FlashAttention only reads/writes Q,K,V,O -> ~4 * B * S * N * H * 2 per layer
        const flashAttnGB = (4 * B * S * N * H * 2) / 1e9;
        kpis.innerHTML = [
          { t: '当前 KV Cache（80 层）', v: `${kvCurGB.toFixed(1)} GB`, c: 'var(--success)' },
          { t: '相比 MHA 节省倍数', v: `${(kvMhaGB / kvCurGB).toFixed(0)}×`, c: 'var(--primary)' },
          { t: '朴素 Attention 单层 S×S 矩阵', v: `${stdAttnGB.toFixed(1)} GB`, c: 'var(--danger)' },
          { t: 'FlashAttention 单层 HBM 访存', v: `${flashAttnGB.toFixed(2)} GB`, c: 'var(--success)' }
        ].map(x => `<div class="w-kpi"><div class="w-kpi-label">${x.t}</div><div class="w-kpi-val" style="color:${x.c}">${x.v}</div></div>`).join('');
        note.textContent = `在 S=${S.toLocaleString()} 长上下文下：若不用 FlashAttention，仅单层的 Attention 分数矩阵就需要写回 ${stdAttnGB.toFixed(1)} GB 到 HBM（O(S²) 爆炸）；而 FlashAttention 把分块留在片上 SRAM/VMEM 里在线算 Softmax，将单层 HBM 读写骤降了 ${(stdAttnGB / flashAttnGB).toFixed(0)} 倍！`;
      }
      el.querySelectorAll('[data-g]').forEach(btn => btn.addEventListener('click', () => {
        K = +btn.dataset.g;
        el.querySelectorAll('[data-g]').forEach(x => x.classList.toggle('active', x === btn));
        draw();
      }));
      sEl.addEventListener('input', draw); bEl.addEventListener('input', draw); draw();
    },

    // --------------------------------------------------------
    // Part 5: Optimal FSDP×TP Split + Pipeline Bubble Calculator
    // --------------------------------------------------------
    'training-opt-split'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互演示 · 最优 FSDP×TP 配比公式与流水线气泡（Pipeline Bubble）计算器</div>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>总芯片数 N</span><span class="w-val" data-vn>512</span></span><input type="range" min="6" max="12" step="1" value="9" data-n /></label>
          <label class="w-field"><span class="w-field-row"><span>全局 Token Batch B</span><span class="w-val" data-vb>2.0M</span></span><input type="range" min="18" max="24" step="1" value="21" data-b /></label>
          <label class="w-field"><span class="w-field-row"><span>流水线阶段 P / 微批次 M</span><span class="w-val" data-vp>P=4, M=16</span></span><input type="range" min="1" max="32" step="1" value="16" data-m /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
        <div class="w-note" data-note></div>
      `;
      const nEl = el.querySelector('[data-n]'), bEl = el.querySelector('[data-b]'), mEl = el.querySelector('[data-m]');
      const vn = el.querySelector('[data-vn]'), vb = el.querySelector('[data-vb]'), vp = el.querySelector('[data-vp]');
      const kpis = el.querySelector('[data-kpis]'), note = el.querySelector('[data-note]');
      function draw() {
        const N = 1 << +nEl.value, B = 1 << +bEl.value, M = +mEl.value, P = 4, F = 28672;
        vn.textContent = `${N} chips`; vb.textContent = `${(B / 1e6).toFixed(2)}M`; vp.textContent = `P=${P}, M=${M}`;
        // X_opt = sqrt((B / F) * N) assuming M_X = M_Y = 1
        const xOpt = Math.min(N, Math.max(1, Math.sqrt((B / F) * N)));
        const yOpt = Math.max(1, N / xOpt);
        const minBatchPerChip = (2550 * 2550) / (2 * F); // ~113 tokens/chip
        const curBatchPerChip = B / N;
        const bubblePct = ((P - 1) / (M + P - 1)) * 100;
        kpis.innerHTML = [
          { t: '理论最优 FSDP 路数 X_opt', v: `~${xOpt.toFixed(0)}`, c: 'var(--primary)' },
          { t: '对应张量并行 Y_opt', v: `~${yOpt.toFixed(1)}`, c: 'var(--warning)' },
          { t: '当前单卡 Batch / 最小门槛', v: `${curBatchPerChip.toFixed(0)} / ${minBatchPerChip.toFixed(0)}`, c: curBatchPerChip >= minBatchPerChip ? 'var(--success)' : 'var(--danger)' },
          { t: '流水线气泡占比 (P-1)/(M+P-1)', v: `${bubblePct.toFixed(1)}%`, c: bubblePct <= 15 ? 'var(--success)' : 'var(--danger)' }
        ].map(x => `<div class="w-kpi"><div class="w-kpi-label">${x.t}</div><div class="w-kpi-val" style="color:${x.c}">${x.v}</div></div>`).join('');
        note.textContent = `组合 FSDP + TP 把每卡最小有效 token batch 从纯 FSDP 的 ~2550 降到了约 ${minBatchPerChip.toFixed(0)} tokens/卡；而在流水线并行中，只要让微批次数 M ≥ 4×P（当前 M=${M}, P=${P}），就能把流水线空闲气泡压到 20% 以下！`;
      }
      [nEl, bEl, mEl].forEach(x => x.addEventListener('input', draw)); draw();
    },

    // --------------------------------------------------------
    // Part 6: LLaMA 3 End-to-End Training Run Planner
    // --------------------------------------------------------
    'llama3-train-planner'(el) {
      const MODELS = {
        m8:   { name: 'LLaMA 3 - 8B',   P: 8e9,   tok: 15e12 },
        m70:  { name: 'LLaMA 3 - 70B',  P: 70e9,  tok: 15e12 },
        m405: { name: 'LLaMA 3 - 405B', P: 405e9, tok: 15e12 }
      };
      let curM = 'm70';
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互规划器 · LLaMA 3（15T Tokens）全流程训练算力与工期估算</div>
          <div class="w-btn-group">
            ${Object.entries(MODELS).map(([k, m]) => `<button type="button" class="w-btn ${k === curM ? 'active' : ''}" data-m="${k}">${m.name}</button>`).join('')}
          </div>
        </div>
        <div class="w-controls">
          <label class="w-field"><span>集群芯片型号</span><select data-hw><option value="v5p" selected>TPU v5p (459 TF/s, 95GB)</option><option value="h100">NVIDIA H100 (989 TF/s, 80GB)</option><option value="v5e">TPU v5e (197 TF/s, 16GB)</option></select></label>
          <label class="w-field"><span class="w-field-row"><span>集群芯片总数 N</span><span class="w-val" data-vn>2048</span></span><input type="range" min="8" max="14" step="1" value="11" data-n /></label>
          <label class="w-field"><span class="w-field-row"><span>实际算力利用率 MFU</span><span class="w-val" data-vm>45%</span></span><input type="range" min="25" max="65" step="5" value="45" data-mfu /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
        <div class="w-note" data-note></div>
      `;
      const hwEl = el.querySelector('[data-hw]'), nEl = el.querySelector('[data-n]'), mEl = el.querySelector('[data-mfu]');
      const vn = el.querySelector('[data-vn]'), vm = el.querySelector('[data-vm]'), kpis = el.querySelector('[data-kpis]'), note = el.querySelector('[data-note]');
      const HW = { v5p: { tf: 459, hbm: 95 }, h100: { tf: 989, hbm: 80 }, v5e: { tf: 197, hbm: 16 } };
      function draw() {
        const m = MODELS[curM], hw = HW[hwEl.value], N = 1 << +nEl.value, mfu = +mEl.value / 100;
        vn.textContent = `${N.toLocaleString()} chips`; vm.textContent = `${+mEl.value}%`;
        const totalFlops = 6 * m.P * m.tok;
        const effFlopsPerSec = N * hw.tf * 1e12 * mfu;
        const days = totalFlops / effFlopsPerSec / 86400;
        const statePerChipGB = (m.P * 16) / (N * 1e9);
        const tokPerSec = effFlopsPerSec / (6 * m.P);
        kpis.innerHTML = [
          { t: '训练总计算量 (6ND)', v: `${(totalFlops / 1e24).toFixed(2)} YFLOPs`, c: 'var(--primary)' },
          { t: '预计总训练天数', v: `${days.toFixed(1)} 天`, c: days > 90 ? 'var(--warning)' : 'var(--success)' },
          { t: '全集群训练吞吐', v: `${(tokPerSec / 1e6).toFixed(2)}M tok/s`, c: 'var(--text)' },
          { t: 'FSDP 全切分静态显存/卡', v: `${statePerChipGB.toFixed(1)} / ${hw.hbm} GB`, c: statePerChipGB > hw.hbm ? 'var(--danger)' : 'var(--success)' }
        ].map(x => `<div class="w-kpi"><div class="w-kpi-label">${x.t}</div><div class="w-kpi-val" style="color:${x.c}">${x.v}</div></div>`).join('');
        note.textContent = `使用 6·P·D 法则：训练 ${m.name} 跑完 15T tokens 需要 ${(totalFlops / 1e24).toFixed(2)}×10²⁴ FLOPs。在 ${N.toLocaleString()} 张卡、MFU=${+mEl.value}% 下需要约 ${days.toFixed(1)} 天（每步 4M tokens 约耗时 ${(4e6 / tokPerSec).toFixed(2)} 秒）。`;
      }
      el.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', () => {
        curM = b.dataset.m; el.querySelectorAll('[data-m]').forEach(x => x.classList.toggle('active', x === b)); draw();
      }));
      hwEl.addEventListener('change', draw); nEl.addEventListener('input', draw); mEl.addEventListener('input', draw); draw();
    },

    // --------------------------------------------------------
    // Part 7: Prefill vs Decode Side-by-Side Roofline Comparator
    // --------------------------------------------------------
    'prefill-vs-decode'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互对比 · Prefill（首字延迟 TTFT）vs Decode（逐字延迟 TPOT）本质差异</div>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>输入提示词长度 S_in</span><span class="w-val" data-vs>2048</span></span><input type="range" min="128" max="8192" step="128" value="2048" data-s /></label>
          <label class="w-field"><span class="w-field-row"><span>并发请求数 Batch B</span><span class="w-val" data-vb>16</span></span><input type="range" min="1" max="256" step="1" value="16" data-b /></label>
          <label class="w-field"><span class="w-field-row"><span>输出生成长度 S_out</span><span class="w-val" data-vo>256</span></span><input type="range" min="32" max="1024" step="32" value="256" data-o /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
        <div class="w-note" data-note></div>
      `;
      const sEl = el.querySelector('[data-s]'), bEl = el.querySelector('[data-b]'), oEl = el.querySelector('[data-o]');
      const vs = el.querySelector('[data-vs]'), vb = el.querySelector('[data-vb]'), vo = el.querySelector('[data-vo]');
      const kpis = el.querySelector('[data-kpis]'), note = el.querySelector('[data-note]');
      function draw() {
        const Sin = +sEl.value, B = +bEl.value, Sout = +oEl.value;
        vs.textContent = Sin; vb.textContent = B; vo.textContent = Sout;
        // 70B bf16 on 8x H100 (8*989 TF, 8*3.35 TB/s, ridge ~295)
        const peak = 8 * 989e12, bw = 8 * 3.35e12, params = 70e9, wtBytes = 2 * params;
        // Prefill processes B * Sin tokens at once
        const prefFlops = 2 * B * Sin * params;
        const ttft = Math.max(prefFlops / peak, wtBytes / bw);
        const prefI = B * Sin;
        // Decode processes B tokens per step, repeated Sout times
        const decFlops = 2 * B * params;
        const kvBytes = B * (Sin + Sout / 2) * 163840 * 2;
        const tpot = Math.max(decFlops / peak, (wtBytes + kvBytes) / bw);
        const totalDec = tpot * Sout;
        kpis.innerHTML = [
          { t: 'Prefill 算术强度 (≈B·S_in)', v: `${prefI.toLocaleString()} (计算受限)`, c: 'var(--success)' },
          { t: '首字延迟 TTFT', v: `${(ttft * 1000).toFixed(0)} ms`, c: 'var(--primary)' },
          { t: 'Decode 单步算术强度 (≈B)', v: `${B} (${B >= 295 ? '计算受限' : '显存受限'})`, c: B >= 295 ? 'var(--success)' : 'var(--danger)' },
          { t: `生成 ${Sout} 字总耗时 (TPOT×S_out)`, v: `${totalDec.toFixed(2)} s (${(tpot * 1000).toFixed(1)}ms/字)`, c: 'var(--warning)' }
        ].map(x => `<div class="w-kpi"><div class="w-kpi-label">${x.t}</div><div class="w-kpi-val" style="color:${x.c}">${x.v}</div></div>`).join('');
        note.textContent = `同样跑 70B 模型：Prefill 一次吞进 ${prefI.toLocaleString()} 个 token，算力瞬间拉满；而 Decode 每步只吞 ${B} 个 token，却要把 ${(wtBytes / 1e9).toFixed(0)} GB 权重 + ${(kvBytes / 1e9).toFixed(1)} GB KV Cache 搬一遍，这就是为什么要做「Prefill / Decode 分离部署（Disaggregation）」！`;
      }
      [sEl, bEl, oEl].forEach(x => x.addEventListener('input', draw)); draw();
    },

    // --------------------------------------------------------
    // Part 8: LLaMA 3-70B Pareto & Step-Time Breakdown
    // --------------------------------------------------------
    'llama3-serve-pareto'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互演示 · LLaMA 3-70B（int8）在 TPU v5e 上的延迟拆解与吞吐-延迟权衡</div>
          <span class="w-badge" style="background:var(--primary-soft);color:var(--primary);" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span>TPU v5e 卡数 (张量并行)</span><select data-n><option value="4">4 卡 (64GB · 装不下 70B int8)</option><option value="8" selected>8 卡 (128GB · 2×4)</option><option value="16">16 卡 (256GB · 4×4)</option><option value="32">32 卡 (512GB · 4×8)</option></select></label>
          <label class="w-field"><span class="w-field-row"><span>并发 Batch B</span><span class="w-val" data-vb>32</span></span><input type="range" min="1" max="256" step="1" value="32" data-b /></label>
          <label class="w-field"><span class="w-field-row"><span>上下文长度 S</span><span class="w-val" data-vs>8192</span></span><input type="range" min="1024" max="32768" step="1024" value="8192" data-s /></label>
        </div>
        <div data-bars style="margin-bottom:0.75rem;"></div>
        <div class="w-kpis" data-kpis></div>
      `;
      const nEl = el.querySelector('[data-n]'), bEl = el.querySelector('[data-b]'), sEl = el.querySelector('[data-s]');
      const vb = el.querySelector('[data-vb]'), vs = el.querySelector('[data-vs]'), badge = el.querySelector('[data-badge]');
      const bars = el.querySelector('[data-bars]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const N = +nEl.value, B = +bEl.value, S = +sEl.value;
        vb.textContent = B; vs.textContent = S.toLocaleString();
        const hbmTot = N * 16, bwTot = N * 820e9, peakTot = N * 394e12;
        const wtB = 70e9, kvB = B * S * 163840;
        const tWt = wtB / bwTot;
        const tKv = kvB / bwTot;
        // 80 layers * 2 AllReduce per layer of [B, 8192] bf16 over 2D ICI (~90 GB/s bidirectional per axis)
        const tIci = (80 * 2 * (2 * B * 8192)) / (90e9);
        const tMath = (2 * B * 70e9) / peakTot;
        const stepT = Math.max(tMath, tWt + tKv) + tIci;
        const memGB = (wtB + kvB) / 1e9;
        const oom = memGB > hbmTot;
        badge.style.color = oom ? 'var(--danger)' : 'var(--success)';
        badge.style.background = oom ? 'var(--danger-soft)' : 'var(--success-soft)';
        badge.textContent = oom ? `OOM (${memGB.toFixed(0)}/${hbmTot} GB)` : `正常 (${memGB.toFixed(0)}/${hbmTot} GB)`;
        const sumBar = tWt + tKv + tIci + tMath;
        bars.innerHTML = `
          <div style="font-size:0.78rem;color:var(--text-muted);margin-bottom:4px;">单步 Decode 耗时构成（权重 HBM / KV HBM / ICI 通信 / 算力参考）</div>
          <div style="height:22px;border-radius:6px;overflow:hidden;display:flex;background:var(--bg);border:1px solid var(--border);font-size:11px;color:#fff;font-weight:600;">
            <div style="width:${(tWt / sumBar) * 100}%;background:var(--primary);display:flex;align-items:center;justify-content:center;">${tWt / sumBar > 0.14 ? '权重' : ''}</div>
            <div style="width:${(tKv / sumBar) * 100}%;background:var(--warning);display:flex;align-items:center;justify-content:center;">${tKv / sumBar > 0.14 ? 'KV' : ''}</div>
            <div style="width:${(tIci / sumBar) * 100}%;background:var(--danger);display:flex;align-items:center;justify-content:center;">${tIci / sumBar > 0.12 ? 'ICI' : ''}</div>
            <div style="width:${(tMath / sumBar) * 100}%;background:var(--success);display:flex;align-items:center;justify-content:center;">${tMath / sumBar > 0.14 ? '算力' : ''}</div>
          </div>
        `;
        kpis.innerHTML = [
          { t: '单步延迟 TPOT', v: `${(stepT * 1000).toFixed(1)} ms` },
          { t: '单用户速度', v: `${(1 / stepT).toFixed(1)} tok/s` },
          { t: '单卡吞吐', v: `${(B / stepT / N).toFixed(1)} tok/s/chip` },
          { t: '权重 / KV / ICI', v: `${(tWt * 1e3).toFixed(1)} / ${(tKv * 1e3).toFixed(1)} / ${(tIci * 1e3).toFixed(1)} ms` }
        ].map(x => `<div class="w-kpi"><div class="w-kpi-label">${x.t}</div><div class="w-kpi-val">${x.v}</div></div>`).join('');
      }
      nEl.addEventListener('change', draw); bEl.addEventListener('input', draw); sEl.addEventListener('input', draw); draw();
    },

    // --------------------------------------------------------
    // Part 9: Simulated XProf Trace Diagnostic Lab
    // --------------------------------------------------------
    'xprof-trace-lab'(el) {
      const SCENARIOS = [
        {
          id: 'healthy', label: '① 健康：计算受限 (MFU 58%)', color: 'var(--success)',
          mxu: [[2, 42, 'Matmul Fwd'], [45, 50, 'Matmul Bwd']],
          ici: [[6, 32, 'AllGather (已掩盖)'], [50, 38, 'ReduceScatter (已掩盖)']],
          host: [[0, 4, 'Step启动']],
          diag: '完美状态！ICI 集合通信与 MXU 矩阵乘高度重叠（Overlap），MXU 时间轴几乎无缝衔接，没有白色空闲气泡。'
        },
        {
          id: 'ici', label: '② 通信瓶颈：ICI 阻塞', color: 'var(--danger)',
          mxu: [[2, 16, 'Matmul'], [44, 16, 'Matmul'], [82, 14, 'Matmul']],
          ici: [[18, 26, 'AllReduce 阻塞!'], [60, 22, 'AllReduce 阻塞!']],
          host: [[0, 3, 'Dispatch']],
          diag: '典型症状：MXU 轨道出现大片空白，而 ICI 轨道被长条 AllReduce 填满且未与计算重叠！优化：降低 TP 路数、换 ReduceScatter/AllGather 流水重叠，或调大 Batch。'
        },
        {
          id: 'hbm', label: '③ 显存瓶颈：小 Batch / 未融合', color: 'var(--warning)',
          mxu: [[4, 7, 'fusion'], [18, 6, 'copy'], [32, 8, 'fusion'], [48, 6, 'norm'], [64, 7, 'fusion'], [80, 6, 'copy']],
          ici: [],
          host: [[0, 4, 'Dispatch']],
          diag: '典型症状：Trace 里全是密密麻麻的短小碎块（fusion/copy），HBM 带宽利用率 > 85% 但 MXU 利用率 < 15%！优化：增大 Batch Size、算子融合（Pallas/Triton）、权重量化。'
        },
        {
          id: 'host', label: '④ 宿主机瓶颈：CPU 喂数据太慢', color: 'var(--danger)',
          mxu: [[5, 22, 'Step 1'], [65, 22, 'Step 2']],
          ici: [[8, 16, 'Comms'], [68, 16, 'Comms']],
          host: [[27, 38, 'Python DataLoader / 同步阻塞!']],
          diag: '典型症状：两个 Step 之间 MXU 和 ICI 全部死寂！根因是 Python 主线程调用了同步阻塞（如打印 loss 触发 device_get）或数据预处理太慢。优化：异步预取（prefetch）+ 避免每步打印标量。'
        }
      ];
      let cur = 'healthy';
      function track(name, segs, col) {
        return `
          <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;font-size:0.78rem;">
            <span style="width:62px;color:var(--text-muted);font-family:monospace;flex-shrink:0;">${name}</span>
            <div style="flex:1;height:24px;background:var(--bg);border:1px solid var(--border);border-radius:5px;position:relative;overflow:hidden;">
              ${segs.map(([l, w, t]) => `<div style="position:absolute;left:${l}%;width:${w}%;top:2px;bottom:2px;background:${col};border-radius:4px;color:#fff;font-size:11px;display:flex;align-items:center;justify-content:center;overflow:hidden;white-space:nowrap;padding:0 4px;">${t}</div>`).join('')}
            </div>
          </div>
        `;
      }
      function render() {
        const s = SCENARIOS.find(x => x.id === cur);
        el.innerHTML = `
          <div class="w-header"><div class="w-title">交互诊断 · 模拟 XProf Trace Viewer：切换 4 种真实性能瓶颈现场</div></div>
          <div class="w-btn-group" style="margin-bottom:0.85rem;">
            ${SCENARIOS.map(x => `<button type="button" class="w-btn ${x.id === cur ? 'active' : ''}" data-s="${x.id}">${x.label}</button>`).join('')}
          </div>
          ${track('MXU 算力', s.mxu, 'var(--success)')}
          ${track('ICI 通信', s.ici, 'var(--danger)')}
          ${track('Host CPU', s.host, 'var(--warning)')}
          <div style="margin-top:0.65rem;padding:0.75rem 0.9rem;border-radius:8px;background:var(--bg);border:1px solid var(--border);border-left:4px solid ${s.color};font-size:0.83rem;color:var(--text-muted);">
            <strong style="color:var(--text);">诊断结论：</strong>${s.diag}
          </div>
        `;
        el.querySelectorAll('[data-s]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.s; render(); }));
      }
      render();
    },

    // --------------------------------------------------------
    // Part 10: JAX 3 Sharding Modes Side-by-Side
    // --------------------------------------------------------
    'jax-modes-compare'(el) {
      const MODES = [
        {
          id: 'auto', name: '1. 自动分片（Auto / GSPMD）',
          who: '只标输入/输出分片，中间通信全由 XLA 编译器自动插入',
          pros: '代码最简洁（像写单卡 NumPy），适合快速原型与常见并行策略。',
          code: `mesh = jax.make_mesh((4, 2), ('data', 'model'))
sharding = NamedSharding(mesh, P('data', 'model'))
W = jax.device_put(W, sharding)

@jax.jit
def f(x, W):
    return x @ W  # XLA 自动推导是否插入 AllGather/AllReduce`
        },
        {
          id: 'explicit', name: '2. 显式分片（Explicit / Sharding-in-Types）',
          who: '每个张量的分片信息都是静态类型的一部分，编译期即时报错',
          pros: '彻底告别“编译器偷偷插入隐蔽 AllGather 拖慢速度”的噩梦！',
          code: `mesh = jax.make_mesh((4, 2), ('data', 'model'),
                     axis_types=(AxisType.Explicit, AxisType.Explicit))
# 若分片不兼容直接报类型错，必须显式 reshard：
x_rep = jax.sharding.reshard(x, P('data', None))
y = x_rep @ W  # typeof(y) 确定且透明！`
        },
        {
          id: 'manual', name: '3. 手动分片（Manual / shard_map）',
          who: '自己写单卡视角代码 + 亲手调用 lax.all_gather / psum',
          pros: '100% 掌控通信顺序与 Overlap（如手写 Collective Matmul、Ring Attention）。',
          code: `@partial(shard_map, mesh=mesh,
         in_specs=(P('data', 'model'), P('model', None)),
         out_specs=P('data', None))
def matmul_manual(x_local, w_local):
    partial_out = x_local @ w_local
    return jax.lax.psum(partial_out, axis_name='model')`
        }
      ];
      let cur = 'auto';
      function render() {
        const m = MODES.find(x => x.id === cur);
        el.innerHTML = `
          <div class="w-header"><div class="w-title">交互对比 · JAX 三大分片编程范式（从省心到极致掌控）</div></div>
          <div class="w-btn-group" style="margin-bottom:0.8rem;">
            ${MODES.map(x => `<button type="button" class="w-btn ${x.id === cur ? 'active' : ''}" data-m="${x.id}">${x.name}</button>`).join('')}
          </div>
          <div style="font-size:0.83rem;margin-bottom:0.55rem;color:var(--text-muted);">
            <strong style="color:var(--text);">机制：</strong>${m.who}<br/>
            <strong style="color:var(--success);">优势：</strong>${m.pros}
          </div>
          <pre style="margin:0;padding:0.85rem 1rem;border-radius:8px;background:#0f172a;color:#e2e8f0;font-size:0.8rem;overflow-x:auto;"><code>${m.code.replace(/</g, '&lt;')}</code></pre>
        `;
        el.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.m; render(); }));
      }
      render();
    },

    // --------------------------------------------------------
    // Part 11: Master Flashcards Cheat-Sheet
    // --------------------------------------------------------
    'master-cheatsheet'(el) {
      const CARDS = [
        { cat: 'Roofline', q: '单卡 bf16 Matmul 进入计算受限的临界 token batch 是多少？', a: 'TPU v5e ≈ 240 tokens；NVIDIA H100 ≈ 295 tokens；W8A16 权重量化后门槛减半（~120 / ~148）！' },
        { cat: 'Roofline', q: '2 卡按收缩维 D 切分矩阵乘时，瓶颈取决于 B 还是 D？', a: '完全取决于隐藏维 D（与 B 无关）！因为 B 在计算量与跨卡局部和传输量中同时约掉。' },
        { cat: 'Collectives', q: '大集群双向环上 AllGather 与 ReduceScatter 的耗时公式？', a: 'T ≈ Bytes / (2 · W_ici)，近似与芯片数 N 无关！AllReduce 是它的 2 倍。' },
        { cat: 'Transformer', q: '训练 1 个 Token 的总 FLOPs 经验公式？', a: '约 6 × 参数量（前向 2P + 反向对激活 2P + 反向对权重 2P）。' },
        { cat: 'Training', q: '全量 AdamW 训练的静态显存每参数占多少字节？', a: '约 16 字节/参数（bf16 权重 2 + fp32 主权重 4 + Adam m/v 8 + 梯度 2），70B ≈ 1.12 TB。' },
        { cat: 'Training', q: '混合 FSDP(X) + TP(Y) 的最优 FSDP 路数公式？', a: 'X_opt = √((B/F) · (M_X/M_Y) · N)，能把单卡最小 batch 门槛降到纯 FSDP 的 ~1/8！' },
        { cat: 'Inference', q: '为什么增大 Batch B 救不了 Attention Decode？', a: '每个用户拥有独立的 KV Cache，跨样本零复用，算术强度锁死在 ~1–2（永远 Memory-Bound）！' },
        { cat: 'GPU vs TPU', q: 'H100 规格表写 1979 TF/s，为什么实际稠密算力按 989 TF/s 算？', a: '1979 TF/s 带了 2:4 结构化稀疏前提（*with sparsity），正常稠密矩阵乘必须除以 2。' }
      ];
      const flipped = new Set();
      function render() {
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">全书核心公式闪卡自测（点击卡片翻转核对答案）</div>
            <button type="button" class="w-btn" data-all>${flipped.size === CARDS.length ? '全部收起' : '全部展开'}</button>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:0.65rem;">
            ${CARDS.map((c, i) => {
              const open = flipped.has(i);
              return `
                <button type="button" data-i="${i}" style="text-align:left;padding:0.8rem 0.9rem;border-radius:8px;cursor:pointer;border:1px solid ${open ? 'var(--success)' : 'var(--border)'};background:${open ? 'var(--success-soft)' : 'var(--bg)'};color:var(--text);">
                  <div style="font-size:0.72rem;font-family:monospace;color:var(--primary);font-weight:700;margin-bottom:0.25rem;">${c.cat} ${open ? '· 答案' : '· 点击翻转'}</div>
                  <div style="font-size:0.84rem;font-weight:${open ? '500' : '700'};line-height:1.5;">${open ? c.a : c.q}</div>
                </button>
              `;
            }).join('')}
          </div>
        `;
        el.querySelectorAll('[data-i]').forEach(b => b.addEventListener('click', () => {
          const i = +b.dataset.i;
          flipped.has(i) ? flipped.delete(i) : flipped.add(i);
          render();
        }));
        el.querySelector('[data-all]').addEventListener('click', () => {
          if (flipped.size === CARDS.length) flipped.clear();
          else CARDS.forEach((_, i) => flipped.add(i));
          render();
        });
      }
      render();
    },

    // --------------------------------------------------------
    // Part 12: NVLink Domain vs InfiniBand Fat-Tree & SHARP Lab
    // --------------------------------------------------------
    'nvlink-superpod'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互演示 · GPU 集群拓扑与 SHARP 在网计算对 AllReduce 带宽的影响</div>
        </div>
        <div class="w-controls">
          <label class="w-field"><span>GPU 集群平台</span><select data-plat><option value="h100">H100 HGX (8卡/NVLink4 450GB/s + 跨机 IB 50GB/s)</option><option value="gb200" selected>GB200 NVL72 (72卡/NVLink5 900GB/s + 跨机 IB 100GB/s)</option></select></label>
          <label class="w-field"><span class="w-field-row"><span>参与 AllReduce 的 GPU 数</span><span class="w-val" data-vn>16 GPUs</span></span><input type="range" min="1" max="8" step="1" value="4" data-n /></label>
          <label class="w-field"><span>SHARP 交换机在网归约</span><select data-sharp><option value="1" selected>开启 SHARP（约 2× 带宽增益）</option><option value="0">关闭 SHARP（标准 Ring/Tree）</option></select></label>
        </div>
        <div class="w-kpis" data-kpis></div>
        <div class="w-note" data-note></div>
      `;
      const pEl = el.querySelector('[data-plat]'), nEl = el.querySelector('[data-n]'), sEl = el.querySelector('[data-sharp]');
      const vn = el.querySelector('[data-vn]'), kpis = el.querySelector('[data-kpis]'), note = el.querySelector('[data-note]');
      function draw() {
        const plat = pEl.value, N = 1 << +nEl.value, sharp = +sEl.value === 1;
        vn.textContent = `${N} GPUs`;
        const cfg = plat === 'h100'
          ? { domain: 8, nvlBW: 450, ibBW: 50, name: 'H100 HGX' }
          : { domain: 72, nvlBW: 900, ibBW: 100, name: 'GB200 NVL72' };
        const inDomain = N <= cfg.domain;
        const baseBW = inDomain ? cfg.nvlBW : cfg.ibBW;
        const effAR = baseBW * (sharp ? 1.0 : 0.5); // Ring AllReduce effective = BW/2; SHARP boosts ~2x
        const bytes = 256e6; // 256 MB tensor
        const tAR = bytes / (effAR * 1e9);
        kpis.innerHTML = [
          { t: '通信域类型', v: inDomain ? 'NVLink 域内全互联' : '跨节点 InfiniBand', c: inDomain ? 'var(--success)' : 'var(--danger)' },
          { t: '单卡可用链路带宽', v: `${baseBW} GB/s`, c: 'var(--primary)' },
          { t: '等效 AllReduce 带宽', v: `${effAR.toFixed(0)} GB/s`, c: 'var(--warning)' },
          { t: '256MB AllReduce 耗时', v: fmtUs(tAR), c: 'var(--text)' }
        ].map(x => `<div class="w-kpi"><div class="w-kpi-label">${x.t}</div><div class="w-kpi-val" style="color:${x.c}">${x.v}</div></div>`).join('');
        note.textContent = inDomain
          ? `${cfg.name} 在 ${N} 卡时仍处于 NVLink 高速交换域内（上限 ${cfg.domain} 卡），享受到高达 ${cfg.nvlBW} GB/s 的极致互联！`
          : `超过 ${cfg.domain} 卡后，通信必须跨出 NVLink 域走 InfiniBand 网络，单卡带宽断崖跌至 ${cfg.ibBW} GB/s（落差 ${cfg.nvlBW / cfg.ibBW}×）！这就是为什么张量并行（TP）通常严禁跨出 NVLink 域！`;
      }
      pEl.addEventListener('change', draw); nEl.addEventListener('input', draw); sEl.addEventListener('change', draw); draw();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('.interactive-widget[data-widget]').forEach(el => {
      const fn = GUIDE_WIDGETS[el.dataset.widget];
      if (fn) {
        try { fn(el); } catch (e) { console.error('Guide widget error:', el.dataset.widget, e); }
      }
    });
  });
})();
