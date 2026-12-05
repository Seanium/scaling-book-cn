// Interactive Educational Widgets for How To Scale Your Model (CN)
(function () {
  function fmtUs(sec) {
    const us = sec * 1e6;
    if (us < 1000) return `${us.toFixed(0)} µs`;
    if (us < 1e6) return `${(us / 1000).toFixed(2)} ms`;
    return `${sec.toFixed(2)} s`;
  }

  const REGISTRY = {
    // --------------------------------------------------------
    // Part 0: Interactive Book Learning Map
    // --------------------------------------------------------
    'book-roadmap'(el) {
      const stages = [
        {
          id: 'foundations', label: '第一阶段：底层第一性原理', color: 'var(--primary)',
          items: [
            { href: 'roofline/', part: 'Part 1', name: '屋顶线 Roofline', desc: '算术强度、计算 vs 通信上下界、单卡临界 B≈240 与跨卡临界 D' },
            { href: 'tpus/', part: 'Part 2', name: 'TPU 硬件架构', desc: 'MXU / VPU / VMEM / HBM 与 2D/3D Torus ICI 互联拓扑' },
            { href: 'sharding/', part: 'Part 3', name: '分片矩阵乘法', desc: 'AllGather / ReduceScatter / AllReduce / AllToAll 通信代价公式' }
          ]
        },
        {
          id: 'training', label: '第二阶段：Transformer 与大规模训练', color: 'var(--success)',
          items: [
            { href: 'transformers/', part: 'Part 4', name: 'Transformer 数学', desc: '6ND 训练 FLOPs、KV Cache 体积、GQA/MQA、FlashAttention 与 MoE' },
            { href: 'training/', part: 'Part 5', name: '训练并行策略', desc: '纯 DP、FSDP (ZeRO)、张量并行 TP、流水线 PP 与混合最优配比' },
            { href: 'applied-training/', part: 'Part 6', name: '实战：训练 LLaMA 3', desc: '亲手规划 LLaMA 3-70B 在 TPU 集群上的显存、通信与吞吐账本' }
          ]
        },
        {
          id: 'inference', label: '第三阶段：推理服务、剖析与 GPU', color: 'var(--warning)',
          items: [
            { href: 'inference/', part: 'Part 7', name: 'Transformer 推理', desc: 'Prefill vs Decode、TTFT/TPOT、KV Cache 瓶颈、量化与投机采样' },
            { href: 'applied-inference/', part: 'Part 8', name: '实战：部署 LLaMA 3-70B', desc: '吞吐-延迟 Pareto 前沿、分片选择与每 token 延迟拆解' },
            { href: 'profiling/', part: 'Part 9', name: '性能剖析 Profiling', desc: '用 XProf 看懂 Trace 时间轴、MFU 与通信气泡定位' },
            { href: 'jax-stuff/', part: 'Part 10', name: 'JAX 分片编程', desc: 'Mesh、NamedSharding、jit、shard_map 与手动集合通信实战' },
            { href: 'gpus/', part: 'Part 12', name: 'GPU 深度解析', desc: 'SM / Tensor Core / Warp、NVLink / InfiniBand / SHARP 与 TPU 对比' }
          ]
        }
      ];
      let active = 'foundations';
      function render() {
        const cur = stages.find(s => s.id === active);
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互导览 · 全书知识依赖地图</div>
            <div class="w-btn-group">
              ${stages.map(s => `<button type="button" class="w-btn ${s.id === active ? 'active' : ''}" data-st="${s.id}">${s.label}</button>`).join('')}
            </div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:0.65rem;">
            ${cur.items.map(it => `
              <a href="${it.href}" style="display:block;padding:0.75rem 0.85rem;border-radius:8px;border:1px solid var(--border);background:var(--bg);text-decoration:none;color:var(--text);">
                <div style="font-size:0.74rem;font-family:monospace;color:${cur.color};font-weight:700;">${it.part}</div>
                <div style="font-weight:700;font-size:0.92rem;margin:0.15rem 0 0.3rem;">${it.name} →</div>
                <div style="font-size:0.8rem;color:var(--text-muted);line-height:1.5;">${it.desc}</div>
              </a>
            `).join('')}
          </div>
        `;
        el.querySelectorAll('[data-st]').forEach(b => b.addEventListener('click', () => { active = b.dataset.st; render(); }));
      }
      render();
    },

    // --------------------------------------------------------
    // Part 1 Widget A: Overlap Timeline (T_math vs T_comms)
    // --------------------------------------------------------
    'roofline-overlap'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互演示 · 计算与通信重叠（T_lower vs T_upper）</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field">
            <span class="w-field-row"><span>计算耗时 T_math</span><span class="w-val" data-vm>18 ms</span></span>
            <input type="range" min="1" max="50" value="18" data-im />
          </label>
          <label class="w-field">
            <span class="w-field-row"><span>通信耗时 T_comms</span><span class="w-val" data-vc>32 ms</span></span>
            <input type="range" min="1" max="50" value="32" data-ic />
          </label>
        </div>
        <div data-body></div>
      `;
      const im = el.querySelector('[data-im]'), ic = el.querySelector('[data-ic]');
      const vm = el.querySelector('[data-vm]'), vc = el.querySelector('[data-vc]');
      const badge = el.querySelector('[data-badge]'), body = el.querySelector('[data-body]');
      function draw() {
        const tm = +im.value, tc = +ic.value, tLow = Math.max(tm, tc), tUp = tm + tc;
        const util = (tm / tLow) * 100, isComp = tm >= tc;
        vm.textContent = `${tm} ms`; vc.textContent = `${tc} ms`;
        badge.style.color = isComp ? 'var(--success)' : 'var(--danger)';
        badge.style.background = isComp ? 'var(--success-soft)' : 'var(--danger-soft)';
        badge.textContent = isComp ? 'Compute-Bound · 算力吃满 100%' : `Comms-Bound · 算力仅用 ${util.toFixed(0)}%（${(100 - util).toFixed(0)}% 空转）`;
        body.innerHTML = `
          <div style="font-size:0.8rem;margin-bottom:0.55rem;">
            <div style="display:flex;justify-content:space-between;margin-bottom:4px;color:var(--text-muted);">
              <span>串行上界 T_upper = T_math + T_comms</span><strong style="color:var(--text);font-family:monospace;">${tUp} ms</strong>
            </div>
            <div style="height:20px;border-radius:6px;overflow:hidden;display:flex;background:var(--bg);border:1px solid var(--border);">
              <div style="width:${tm}%;background:var(--success);color:#fff;font-size:11px;display:flex;align-items:center;justify-content:center;">${tm >= 8 ? '计算' : ''}</div>
              <div style="width:${tc}%;background:var(--danger);color:#fff;font-size:11px;display:flex;align-items:center;justify-content:center;">${tc >= 8 ? '通信' : ''}</div>
            </div>
          </div>
          <div style="font-size:0.8rem;">
            <div style="display:flex;justify-content:space-between;margin-bottom:4px;color:var(--text-muted);">
              <span>理想重叠下界 T_lower = max(T_math, T_comms)</span><strong style="color:var(--text);font-family:monospace;">${tLow} ms（比上界快 ${(tUp / tLow).toFixed(2)}×）</strong>
            </div>
            <div style="padding:6px;border-radius:6px;background:var(--bg);border:1px solid var(--border);display:grid;gap:5px;">
              <div style="display:flex;align-items:center;gap:8px;"><span style="width:34px;color:var(--text-muted);">计算</span><div style="flex:1;height:13px;background:var(--bg-subtle);border-radius:4px;position:relative;overflow:hidden;"><div style="width:${tm}%;height:100%;background:var(--success);border-radius:4px;"></div>${!isComp ? `<div style="position:absolute;top:0;left:${tm}%;width:${tc - tm}%;height:100%;background:repeating-linear-gradient(45deg,transparent,transparent 4px,var(--border) 4px,var(--border) 6px);"></div>` : ''}</div></div>
              <div style="display:flex;align-items:center;gap:8px;"><span style="width:34px;color:var(--text-muted);">通信</span><div style="flex:1;height:13px;background:var(--bg-subtle);border-radius:4px;overflow:hidden;"><div style="width:${tc}%;height:100%;background:var(--danger);border-radius:4px;"></div></div></div>
            </div>
          </div>
        `;
      }
      im.addEventListener('input', draw); ic.addEventListener('input', draw); draw();
    },

    // --------------------------------------------------------
    // Part 1 Widget B: Dual-BW Log/Linear Roofline Explorer
    // --------------------------------------------------------
    'roofline-dual-bw'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互演示 · 双带宽屋顶线（红/黄/绿三区 + 对数/线性切换）</div>
          <div class="w-btn-group">
            <button type="button" class="w-btn active" data-mode="log">双对数坐标</button>
            <button type="button" class="w-btn" data-mode="lin">普通线性坐标</button>
          </div>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>低带宽 BW1</span><span class="w-val" data-vb1>0.8 TB/s</span></span><input type="range" min="0.4" max="2.0" step="0.1" value="0.8" data-b1 /></label>
          <label class="w-field"><span class="w-field-row"><span>高带宽 BW2</span><span class="w-val" data-vb2>2.4 TB/s</span></span><input type="range" min="1.2" max="4.0" step="0.1" value="2.4" data-b2 /></label>
          <label class="w-field"><span class="w-field-row"><span>峰值算力 Peak</span><span class="w-val" data-vp>200 TF/s</span></span><input type="range" min="100" max="1000" step="20" value="200" data-pk /></label>
        </div>
        <div style="display:flex;flex-wrap:wrap;gap:0.4rem;align-items:center;margin-bottom:0.7rem;font-size:0.78rem;">
          <span style="color:var(--text-muted);">算法点：</span>
          <button type="button" class="w-btn" data-ai="0.5">点积 (0.5)</button>
          <button type="button" class="w-btn" data-ai="30">Algo 1 红区 (30)</button>
          <button type="button" class="w-btn active" data-ai="150">黄区 (150)</button>
          <button type="button" class="w-btn" data-ai="500">Algo 2 绿区 (500)</button>
          <span data-anote style="margin-left:auto;font-family:monospace;font-weight:600;"></span>
        </div>
        <div class="w-svg-wrap"><svg viewBox="0 0 680 265" data-svg></svg></div>
        <div class="w-note">提示：在双对数图上，斜坡方程为 log(P) = 1·log(I) + log(BW)，因此提高带宽（BW1→BW2）是把斜坡<strong>平行上移</strong>，斜率恒为 1。</div>
      `;
      let mode = 'log', algoI = 150;
      const b1El = el.querySelector('[data-b1]'), b2El = el.querySelector('[data-b2]'), pkEl = el.querySelector('[data-pk]');
      const vb1 = el.querySelector('[data-vb1]'), vb2 = el.querySelector('[data-vb2]'), vp = el.querySelector('[data-vp]');
      const anote = el.querySelector('[data-anote]'), svg = el.querySelector('[data-svg]');

      function draw() {
        let bw1 = +b1El.value, bw2 = +b2El.value;
        if (bw2 <= bw1) { bw2 = +(bw1 + 0.2).toFixed(1); b2El.value = bw2; }
        const peak = +pkEl.value;
        vb1.textContent = `${bw1.toFixed(1)} TB/s`; vb2.textContent = `${bw2.toFixed(1)} TB/s`; vp.textContent = `${peak} TF/s`;
        const r1 = peak / bw1, r2 = peak / bw2;
        const p1 = Math.min(peak, bw1 * algoI), p2 = Math.min(peak, bw2 * algoI);
        anote.textContent = `I=${algoI} → BW1: ${p1.toFixed(1)} TF / BW2: ${p2.toFixed(1)} TF`;

        const W = 680, H = 265, mL = 58, mR = 22, mT = 22, mB = 40, pW = W - mL - mR, pH = H - mT - mB;
        if (mode === 'log') {
          const xMin = Math.log10(0.3), xMax = Math.log10(2000), yMin = Math.log10(0.2), yMax = Math.log10(2000);
          const xs = v => mL + ((Math.log10(v) - xMin) / (xMax - xMin)) * pW;
          const ys = v => mT + pH - ((Math.log10(v) - yMin) / (yMax - yMin)) * pH;
          let grid = '';
          for (const t of [0.5, 1, 10, 100, 1000]) {
            const x = xs(t);
            grid += `<line x1="${x}" y1="${mT}" x2="${x}" y2="${mT + pH}" stroke="var(--border)" stroke-dasharray="2,3"/><text x="${x}" y="${mT + pH + 16}" text-anchor="middle" font-size="12" fill="var(--text-muted)">${t}</text>`;
          }
          for (const t of [1, 10, 100, 1000]) {
            const y = ys(t);
            grid += `<line x1="${mL}" y1="${y}" x2="${mL + pW}" y2="${y}" stroke="var(--border)" stroke-dasharray="2,3"/><text x="${mL - 8}" y="${y + 4}" text-anchor="end" font-size="12" fill="var(--text-muted)">${t}</text>`;
          }
          const rx1 = xs(Math.min(2000, r1)), rx2 = xs(Math.min(2000, r2)), ry = ys(peak), xEnd = xs(2000);
          const i01 = Math.max(0.3, 0.2 / bw1), i02 = Math.max(0.3, 0.2 / bw2);
          const ax = xs(Math.max(0.3, Math.min(2000, algoI)));
          svg.innerHTML = `
            <rect x="${mL}" y="${mT}" width="${Math.max(0, rx2 - mL)}" height="${pH}" fill="var(--danger)" fill-opacity="0.09"/>
            <rect x="${rx2}" y="${mT}" width="${Math.max(0, rx1 - rx2)}" height="${pH}" fill="var(--warning)" fill-opacity="0.10"/>
            <rect x="${rx1}" y="${mT}" width="${Math.max(0, xEnd - rx1)}" height="${pH}" fill="var(--success)" fill-opacity="0.09"/>
            ${grid}
            <line x1="${mL}" y1="${mT}" x2="${mL}" y2="${mT + pH}" stroke="var(--border)" stroke-width="1.2"/>
            <line x1="${mL}" y1="${mT + pH}" x2="${mL + pW}" y2="${mT + pH}" stroke="var(--border)" stroke-width="1.2"/>
            <text x="${mL + pW / 2}" y="${H - 5}" text-anchor="middle" font-size="12" fill="var(--text-muted)">算术强度 I (FLOPs/Byte，双对数坐标)</text>
            <text x="15" y="${mT + pH / 2}" text-anchor="middle" font-size="12" fill="var(--text-muted)" transform="rotate(-90 15 ${mT + pH / 2})">吞吐 TF/s</text>
            <polyline points="${xs(i02)},${ys(bw2 * i02)} ${rx2},${ry} ${xEnd},${ry}" fill="none" stroke="var(--warning)" stroke-width="2.6"/>
            <polyline points="${xs(i01)},${ys(bw1 * i01)} ${rx1},${ry} ${xEnd},${ry}" fill="none" stroke="var(--danger)" stroke-width="2.4" stroke-dasharray="6,3"/>
            <line x1="${rx1}" y1="${ry}" x2="${xEnd}" y2="${ry}" stroke="var(--success)" stroke-width="2.8"/>
            <line x1="${ax}" y1="${mT}" x2="${ax}" y2="${mT + pH}" stroke="var(--primary)" stroke-dasharray="3,3" stroke-width="1.4"/>
            <circle cx="${ax}" cy="${ys(Math.max(0.2, p1))}" r="5" fill="var(--danger)" stroke="var(--bg)" stroke-width="1.5"/>
            <circle cx="${ax}" cy="${ys(Math.max(0.2, p2))}" r="5" fill="var(--warning)" stroke="var(--bg)" stroke-width="1.5"/>
            <text x="${rx2}" y="${Math.max(mT + 13, ry - 7)}" text-anchor="middle" font-size="12" fill="var(--warning)" font-weight="600">I*(BW2)=${r2.toFixed(0)}</text>
            <text x="${rx1}" y="${Math.max(mT + 13, ry - 7)}" text-anchor="middle" font-size="12" fill="var(--danger)" font-weight="600">I*(BW1)=${r1.toFixed(0)}</text>
          `;
        } else {
          const xMax = 1000, yMax = 1050;
          const xs = v => mL + (v / xMax) * pW, ys = v => mT + pH - (v / yMax) * pH;
          let grid = '';
          for (const t of [0, 200, 400, 600, 800, 1000]) {
            const x = xs(t), y = ys(t);
            grid += `<line x1="${x}" y1="${mT}" x2="${x}" y2="${mT + pH}" stroke="var(--border)" stroke-dasharray="2,3"/><text x="${x}" y="${mT + pH + 16}" text-anchor="middle" font-size="12" fill="var(--text-muted)">${t}</text>`;
            grid += `<line x1="${mL}" y1="${y}" x2="${mL + pW}" y2="${y}" stroke="var(--border)" stroke-dasharray="2,3"/><text x="${mL - 8}" y="${y + 4}" text-anchor="end" font-size="12" fill="var(--text-muted)">${t}</text>`;
          }
          const rx1 = xs(Math.min(xMax, r1)), ry1 = ys(Math.min(peak, bw1 * xMax));
          const rx2 = xs(Math.min(xMax, r2)), ry2 = ys(Math.min(peak, bw2 * xMax));
          const xEnd = xs(xMax), ry = ys(peak), ax = xs(Math.min(xMax, algoI));
          svg.innerHTML = `
            <rect x="${mL}" y="${mT}" width="${Math.max(0, rx2 - mL)}" height="${pH}" fill="var(--danger)" fill-opacity="0.09"/>
            <rect x="${rx2}" y="${mT}" width="${Math.max(0, rx1 - rx2)}" height="${pH}" fill="var(--warning)" fill-opacity="0.10"/>
            <rect x="${rx1}" y="${mT}" width="${Math.max(0, xEnd - rx1)}" height="${pH}" fill="var(--success)" fill-opacity="0.09"/>
            ${grid}
            <line x1="${mL}" y1="${mT}" x2="${mL}" y2="${mT + pH}" stroke="var(--border)" stroke-width="1.2"/>
            <line x1="${mL}" y1="${mT + pH}" x2="${mL + pW}" y2="${mT + pH}" stroke="var(--border)" stroke-width="1.2"/>
            <text x="${mL + pW / 2}" y="${H - 5}" text-anchor="middle" font-size="12" fill="var(--text-muted)">算术强度 I（线性坐标：斜坡斜率 = BW）</text>
            <text x="15" y="${mT + pH / 2}" text-anchor="middle" font-size="12" fill="var(--text-muted)" transform="rotate(-90 15 ${mT + pH / 2})">吞吐 TF/s</text>
            <polyline points="${xs(0)},${ys(0)} ${rx2},${ry2} ${r2 < xMax ? `${xEnd},${ry}` : ''}" fill="none" stroke="var(--warning)" stroke-width="2.6"/>
            <polyline points="${xs(0)},${ys(0)} ${rx1},${ry1} ${r1 < xMax ? `${xEnd},${ry}` : ''}" fill="none" stroke="var(--danger)" stroke-width="2.4" stroke-dasharray="6,3"/>
            ${r1 < xMax ? `<line x1="${rx1}" y1="${ry}" x2="${xEnd}" y2="${ry}" stroke="var(--success)" stroke-width="2.8"/>` : ''}
            <line x1="${ax}" y1="${mT}" x2="${ax}" y2="${mT + pH}" stroke="var(--primary)" stroke-dasharray="3,3" stroke-width="1.4"/>
            <circle cx="${ax}" cy="${ys(p1)}" r="5" fill="var(--danger)" stroke="var(--bg)" stroke-width="1.5"/>
            <circle cx="${ax}" cy="${ys(p2)}" r="5" fill="var(--warning)" stroke="var(--bg)" stroke-width="1.5"/>
          `;
        }
      }
      el.querySelectorAll('[data-mode]').forEach(b => b.addEventListener('click', () => {
        mode = b.dataset.mode;
        el.querySelectorAll('[data-mode]').forEach(x => x.classList.toggle('active', x === b));
        draw();
      }));
      el.querySelectorAll('[data-ai]').forEach(b => b.addEventListener('click', () => {
        algoI = +b.dataset.ai;
        el.querySelectorAll('[data-ai]').forEach(x => x.classList.toggle('active', x === b));
        draw();
      }));
      [b1El, b2El, pkEl].forEach(x => x.addEventListener('input', draw));
      draw();
    },

    // --------------------------------------------------------
    // Part 1 Widget C: Matmul Exact vs Approx Simulator
    // --------------------------------------------------------
    'roofline-matmul'(el) {
      const CHIPS = {
        v5e_bf16:  { name: 'TPU v5e · bf16',  peak: 197, bw: 820,  a: 2, w: 2, o: 2, u: 'TF' },
        v5e_int8:  { name: 'TPU v5e · int8',  peak: 394, bw: 820,  a: 1, w: 1, o: 1, u: 'TOP' },
        v5e_w8a16: { name: 'TPU v5e · W8A16', peak: 197, bw: 820,  a: 2, w: 1, o: 2, u: 'TF' },
        h100_bf16: { name: 'H100 SXM · bf16', peak: 989, bw: 3350, a: 2, w: 2, o: 2, u: 'TF' },
        v6e_bf16:  { name: 'TPU v6e · bf16',  peak: 910, bw: 1600, a: 2, w: 2, o: 2, u: 'TF' }
      };
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互演示 · 矩阵乘法 Roofline（精确访存 vs B≪D,F 近似）</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span>芯片与精度</span><select data-chip>${Object.entries(CHIPS).map(([k, v]) => `<option value="${k}">${v.name}</option>`).join('')}</select></label>
          <label class="w-field"><span>隐藏维 D = F</span><select data-dim><option value="4096" selected>4096（典型层）</option><option value="1024">1024（小矩阵，激活占比大）</option><option value="8192">8192（超大模型）</option></select></label>
          <label class="w-field"><span class="w-field-row"><span>Token Batch B</span><span class="w-val" data-vb>240</span></span><input type="range" min="1" max="800" value="240" data-b /></label>
        </div>
        <div class="w-kpis">
          <div class="w-kpi"><div class="w-kpi-label">精确强度 vs 近似</div><div class="w-kpi-val" data-k1>—</div></div>
          <div class="w-kpi"><div class="w-kpi-label">硬件拐点 I*</div><div class="w-kpi-val" data-k2>—</div></div>
          <div class="w-kpi"><div class="w-kpi-label">T_math vs T_comms</div><div class="w-kpi-val" data-k3>—</div></div>
          <div class="w-kpi"><div class="w-kpi-label">吞吐（利用率）</div><div class="w-kpi-val" data-k4>—</div></div>
        </div>
        <div class="w-svg-wrap"><svg viewBox="0 0 680 225" data-svg></svg></div>
      `;
      const chipEl = el.querySelector('[data-chip]'), dimEl = el.querySelector('[data-dim]'), bEl = el.querySelector('[data-b]');
      const vb = el.querySelector('[data-vb]'), badge = el.querySelector('[data-badge]'), svg = el.querySelector('[data-svg]');
      const [k1, k2, k3, k4] = ['k1', 'k2', 'k3', 'k4'].map(k => el.querySelector(`[data-${k}]`));
      function draw() {
        const c = CHIPS[chipEl.value], D = +dimEl.value, B = +bEl.value;
        vb.textContent = B;
        const peakF = c.peak * 1e12, bwB = c.bw * 1e9, ridge = peakF / bwB;
        const exact = b => {
          const fl = 2 * b * D * D, by = (c.a + c.o) * b * D + c.w * D * D;
          const tm = fl / peakF, tc = by / bwB;
          return { I: fl / by, tm, tc, perf: (fl / Math.max(tm, tc)) / 1e12 };
        };
        const approx = b => Math.min(c.peak, ((2 * b / c.w) * bwB) / 1e12);
        const cur = exact(B), isComp = cur.tm >= cur.tc;
        k1.textContent = `${cur.I.toFixed(1)} vs ${(2 * B / c.w).toFixed(0)}`;
        k2.textContent = `${ridge.toFixed(0)} OPs/B`;
        k3.innerHTML = `<span style="color:var(--success)">${fmtUs(cur.tm)}</span> / <span style="color:var(--danger)">${fmtUs(cur.tc)}</span>`;
        k4.textContent = `${cur.perf.toFixed(1)} ${c.u} (${((cur.perf / c.peak) * 100).toFixed(0)}%)`;
        badge.style.color = isComp ? 'var(--success)' : 'var(--danger)';
        badge.style.background = isComp ? 'var(--success-soft)' : 'var(--danger-soft)';
        badge.textContent = isComp ? 'Compute-Bound · 算力吃满' : 'Memory-Bound · 等待显存';

        const W = 680, H = 225, mL = 56, mR = 20, mT = 18, mB = 36, pW = W - mL - mR, pH = H - mT - mB;
        const xs = b => mL + (b / 800) * pW, ys = p => mT + pH - (p / (c.peak * 1.12)) * pH;
        let ptsE = '', ptsA = '';
        for (let b = 1; b <= 800; b += 4) {
          ptsE += `${xs(b).toFixed(1)},${ys(exact(b).perf).toFixed(1)} `;
          ptsA += `${xs(b).toFixed(1)},${ys(approx(b)).toFixed(1)} `;
        }
        let grid = '';
        for (const t of [0, 120, 240, 400, 600, 800]) grid += `<line x1="${xs(t)}" y1="${mT}" x2="${xs(t)}" y2="${mT + pH}" stroke="var(--border)" stroke-dasharray="2,3"/><text x="${xs(t)}" y="${mT + pH + 16}" text-anchor="middle" font-size="12" fill="var(--text-muted)">${t}</text>`;
        for (let i = 0; i <= 4; i++) { const v = (c.peak * i) / 4; grid += `<line x1="${mL}" y1="${ys(v)}" x2="${mL + pW}" y2="${ys(v)}" stroke="var(--border)" stroke-dasharray="2,3"/><text x="${mL - 8}" y="${ys(v) + 4}" text-anchor="end" font-size="12" fill="var(--text-muted)">${v.toFixed(0)}</text>`; }
        const col = isComp ? 'var(--success)' : 'var(--danger)';
        svg.innerHTML = `
          ${grid}
          <line x1="${mL}" y1="${mT}" x2="${mL}" y2="${mT + pH}" stroke="var(--border)" stroke-width="1.2"/>
          <line x1="${mL}" y1="${mT + pH}" x2="${mL + pW}" y2="${mT + pH}" stroke="var(--border)" stroke-width="1.2"/>
          <text x="${mL + pW / 2}" y="${H - 4}" text-anchor="middle" font-size="12" fill="var(--text-muted)">Token Batch Size B</text>
          <text x="15" y="${mT + pH / 2}" text-anchor="middle" font-size="12" fill="var(--text-muted)" transform="rotate(-90 15 ${mT + pH / 2})">${c.u}/s</text>
          <polyline points="${ptsA}" fill="none" stroke="var(--text-muted)" stroke-width="1.8" stroke-dasharray="5,4"/>
          <polyline points="${ptsE}" fill="none" stroke="var(--primary)" stroke-width="2.6"/>
          <line x1="${xs(B)}" y1="${ys(cur.perf)}" x2="${xs(B)}" y2="${mT + pH}" stroke="${col}" stroke-dasharray="2,2"/>
          <circle cx="${xs(B)}" cy="${ys(cur.perf)}" r="5.5" fill="${col}" stroke="var(--bg)" stroke-width="1.5"/>
          <text x="${mL + pW - 8}" y="${mT + pH - 28}" text-anchor="end" font-size="12" fill="var(--primary)">── 精确访存 (D=${D})</text>
          <text x="${mL + pW - 8}" y="${mT + pH - 12}" text-anchor="end" font-size="12" fill="var(--text-muted)">- - 近似 (忽略激活)</text>
        `;
      }
      chipEl.addEventListener('change', draw); dimEl.addEventListener('change', draw); bEl.addEventListener('input', draw); draw();
    },

    // --------------------------------------------------------
    // Part 1 Widget D: 2-Chip Network Sharding Roofline
    // --------------------------------------------------------
    'roofline-network'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互演示 · 2 卡按 D 维切分：拖动 B 与 D 验证瓶颈取决于谁</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>隐藏维 D</span><span class="w-val" data-vd>8192</span></span><input type="range" min="1024" max="16384" step="256" value="8192" data-d /></label>
          <label class="w-field"><span class="w-field-row"><span>Batch Size B</span><span class="w-val" data-vb>256</span></span><input type="range" min="16" max="2048" step="16" value="256" data-b /></label>
          <label class="w-field"><span class="w-field-row"><span>片间单向带宽</span><span class="w-val" data-vw>45 GB/s</span></span><input type="range" min="15" max="180" step="5" value="45" data-w /></label>
        </div>
        <div data-body></div>
      `;
      const dEl = el.querySelector('[data-d]'), bEl = el.querySelector('[data-b]'), wEl = el.querySelector('[data-w]');
      const vd = el.querySelector('[data-vd]'), vb = el.querySelector('[data-vb]'), vw = el.querySelector('[data-vw]');
      const badge = el.querySelector('[data-badge]'), body = el.querySelector('[data-body]');
      function draw() {
        const D = +dEl.value, B = +bEl.value, bwGB = +wEl.value, F = 4096, peak = 1.97e14;
        vd.textContent = D; vb.textContent = B; vw.textContent = `${bwGB} GB/s`;
        const tm = (B * D * F) / peak, tc = (2 * B * F) / (bwGB * 1e9);
        const dCrit = 2 * (peak / (bwGB * 1e9)), ratio = tm / tc, isComp = tm >= tc;
        badge.style.color = isComp ? 'var(--success)' : 'var(--danger)';
        badge.style.background = isComp ? 'var(--success-soft)' : 'var(--danger-soft)';
        badge.textContent = isComp ? `Compute-Bound (D > ${dCrit.toFixed(0)})` : `Network-Bound (D < ${dCrit.toFixed(0)})`;
        const m = Math.max(tm, tc);
        body.innerHTML = `
          <div class="w-kpis">
            <div class="w-kpi"><div class="w-kpi-label">单卡计算 T_math</div><div class="w-kpi-val" style="color:var(--success)">${fmtUs(tm)}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">跨卡传输 T_comms</div><div class="w-kpi-val" style="color:var(--danger)">${fmtUs(tc)}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">T_math / T_comms</div><div class="w-kpi-val">${ratio.toFixed(2)}×</div></div>
            <div class="w-kpi"><div class="w-kpi-label">临界隐藏维 D*</div><div class="w-kpi-val">${dCrit.toFixed(0)}</div></div>
          </div>
          <div style="display:grid;gap:6px;font-size:0.8rem;">
            <div style="height:12px;border-radius:4px;background:var(--bg);border:1px solid var(--border);overflow:hidden;"><div style="width:${(tm / m) * 100}%;height:100%;background:var(--success);"></div></div>
            <div style="height:12px;border-radius:4px;background:var(--bg);border:1px solid var(--border);overflow:hidden;"><div style="width:${(tc / m) * 100}%;height:100%;background:var(--danger);"></div></div>
          </div>
          <div class="w-note">观察：无论你怎么拖动 <strong>Batch Size B</strong>，<code>T_math</code> 和 <code>T_comms</code> 同步缩放，比值 <strong>${ratio.toFixed(2)}×</strong> 纹丝不动！</div>
        `;
      }
      [dEl, bEl, wEl].forEach(x => x.addEventListener('input', draw)); draw();
    },

    // --------------------------------------------------------
    // Part 2: TPU Generation & ICI Torus Topology Calculator
    // --------------------------------------------------------
    'tpu-mesh'(el) {
      const TPUS = {
        v4:  { name: 'TPU v4',  bf16: 275, hbmGB: 32,  hbmBW: 1228, iciBW: 45, dim: '3D Torus', links: 6 },
        v5e: { name: 'TPU v5e', bf16: 197, hbmGB: 16,  hbmBW: 820,  iciBW: 45, dim: '2D Torus', links: 4 },
        v5p: { name: 'TPU v5p', bf16: 459, hbmGB: 95,  hbmBW: 2765, iciBW: 90, dim: '3D Torus', links: 6 },
        v6e: { name: 'TPU v6e (Trillium)', bf16: 918, hbmGB: 32, hbmBW: 1640, iciBW: 90, dim: '2D Torus', links: 4 }
      };
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互演示 · TPU 代际规格与 Slice 集群算力/显存/带宽计算器</div>
          <span class="w-badge" style="background:var(--primary-soft);color:var(--primary);" data-dim></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span>TPU 型号</span><select data-tpu>${Object.entries(TPUS).map(([k, v]) => `<option value="${k}" ${k === 'v5p' ? 'selected' : ''}>${v.name}</option>`).join('')}</select></label>
          <label class="w-field"><span class="w-field-row"><span>Slice 芯片数 N</span><span class="w-val" data-vn>64 chips</span></span><input type="range" min="0" max="10" step="1" value="6" data-n /></label>
        </div>
        <div class="w-kpis">
          <div class="w-kpi"><div class="w-kpi-label">总 bf16 算力</div><div class="w-kpi-val" data-k1>—</div></div>
          <div class="w-kpi"><div class="w-kpi-label">总 HBM 显存</div><div class="w-kpi-val" data-k2>—</div></div>
          <div class="w-kpi"><div class="w-kpi-label">单卡 HBM 拐点 I*</div><div class="w-kpi-val" data-k3>—</div></div>
          <div class="w-kpi"><div class="w-kpi-label">单卡单向 ICI 带宽</div><div class="w-kpi-val" data-k4>—</div></div>
        </div>
        <div class="w-note" data-note></div>
      `;
      const tEl = el.querySelector('[data-tpu]'), nEl = el.querySelector('[data-n]'), vn = el.querySelector('[data-vn]'), dimEl = el.querySelector('[data-dim]');
      const [k1, k2, k3, k4] = ['k1', 'k2', 'k3', 'k4'].map(k => el.querySelector(`[data-${k}]`));
      const note = el.querySelector('[data-note]');
      function draw() {
        const t = TPUS[tEl.value], N = 1 << +nEl.value;
        vn.textContent = `${N} chips`; dimEl.textContent = `${t.dim}（每芯片 ${t.links} 条 ICI 链路）`;
        const totalPF = (t.bf16 * N) / 1000;
        const totalTB = (t.hbmGB * N) / 1024;
        const ridge = (t.bf16 * 1000) / t.hbmBW;
        k1.textContent = totalPF >= 1 ? `${totalPF.toFixed(1)} PF/s` : `${(t.bf16 * N).toFixed(0)} TF/s`;
        k2.textContent = totalTB >= 1 ? `${totalTB.toFixed(2)} TB` : `${t.hbmGB * N} GB`;
        k3.textContent = `${ridge.toFixed(0)} FLOPs/B`;
        k4.textContent = `${t.iciBW} GB/s × ${t.links}`;
        note.textContent = `${t.name} 单卡 bf16 算力 ${t.bf16} TF/s，HBM ${t.hbmGB} GB（带宽 ${t.hbmBW} GB/s）。${N} 颗芯片组成的 Slice 总聚合 HBM 带宽高达 ${((t.hbmBW * N) / 1000).toFixed(1)} TB/s，片间按 ${t.dim} 拓扑通过 ICI 直接互联。`;
      }
      tEl.addEventListener('change', draw); nEl.addEventListener('input', draw); draw();
    },

    // --------------------------------------------------------
    // Part 3: Sharded Collectives Cost Simulator
    // --------------------------------------------------------
    'sharding-collectives'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互演示 · 集合通信（AllGather / ReduceScatter / AllReduce / AllToAll）代价对比</div>
          <span class="w-badge" style="background:var(--primary-soft);color:var(--primary);">Ring / 双向环模型</span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>张量总大小（MB）</span><span class="w-val" data-vs>256 MB</span></span><input type="range" min="16" max="2048" step="16" value="256" data-s /></label>
          <label class="w-field"><span class="w-field-row"><span>参与芯片数 N</span><span class="w-val" data-vn>8 chips</span></span><input type="range" min="1" max="6" step="1" value="3" data-n /></label>
          <label class="w-field"><span class="w-field-row"><span>单向链路带宽 W_ici</span><span class="w-val" data-vw>90 GB/s</span></span><input type="range" min="25" max="450" step="5" value="90" data-w /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
        <div class="w-note">核心直觉：在环形双向链路（2×W_ici）上，当 N 较大时，<strong>AllGather 与 ReduceScatter 耗时趋近于常数 Bytes / (2·W_ici)</strong>（几乎与芯片数 N 无关！）；AllReduce ≈ 2×AllGather；而 <strong>AllToAll 仅需约 Bytes / (4·W_ici)</strong>（1D 环）。</div>
      `;
      const sEl = el.querySelector('[data-s]'), nEl = el.querySelector('[data-n]'), wEl = el.querySelector('[data-w]');
      const vs = el.querySelector('[data-vs]'), vn = el.querySelector('[data-vn]'), vw = el.querySelector('[data-vw]');
      const kpis = el.querySelector('[data-kpis]');
      function draw() {
        const mb = +sEl.value, N = 1 << +nEl.value, bwGB = +wEl.value;
        vs.textContent = `${mb} MB`; vn.textContent = `${N} chips`; vw.textContent = `${bwGB} GB/s`;
        const bytes = mb * 1e6, bw = bwGB * 1e9;
        // Ring bidirectional (factor 2 links)
        const ag = ((N - 1) / N) * bytes / (2 * bw);
        const rs = ag;
        const ar = 2 * ag;
        const a2a = bytes / (4 * bw);
        kpis.innerHTML = [
          { name: 'AllGather', t: ag, sub: '拼出完整张量' },
          { name: 'ReduceScatter', t: rs, sub: '求和并分片' },
          { name: 'AllReduce', t: ar, sub: 'RS + AG（2×代价）' },
          { name: 'AllToAll (1D环)', t: a2a, sub: '切分轴转置' }
        ].map(o => `<div class="w-kpi"><div class="w-kpi-label">${o.name}</div><div class="w-kpi-val">${fmtUs(o.t)}</div><div style="font-size:0.72rem;color:var(--text-muted);">${o.sub}</div></div>`).join('');
      }
      [sEl, nEl, wEl].forEach(x => x.addEventListener('input', draw)); draw();
    },

    // --------------------------------------------------------
    // Part 4: Transformer Math (Params, FLOPs, KV Cache)
    // --------------------------------------------------------
    'transformer-math'(el) {
      const MODELS = {
        llama8b:   { name: 'LLaMA 3 - 8B',   L: 32,  D: 4096,  F: 14336, N: 32,  K: 8,  H: 128 },
        llama70b:  { name: 'LLaMA 3 - 70B',  L: 80,  D: 8192,  F: 28672, N: 64,  K: 8,  H: 128 },
        llama405b: { name: 'LLaMA 3 - 405B', L: 126, D: 16384, F: 53248, N: 128, K: 8,  H: 128 }
      };
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互演示 · Transformer 参数量、FLOPs 与 KV Cache 计算器</div>
          <div class="w-btn-group">
            ${Object.entries(MODELS).map(([k, m]) => `<button type="button" class="w-btn ${k === 'llama70b' ? 'active' : ''}" data-m="${k}">${m.name}</button>`).join('')}
          </div>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>上下文长度 S</span><span class="w-val" data-vs>8192</span></span><input type="range" min="512" max="131072" step="512" value="8192" data-s /></label>
          <label class="w-field"><span class="w-field-row"><span>并发 Batch B</span><span class="w-val" data-vb>32</span></span><input type="range" min="1" max="256" step="1" value="32" data-b /></label>
          <label class="w-field"><span>KV 精度</span><select data-kvb><option value="2">bf16 (2 Bytes)</option><option value="1">int8 / fp8 (1 Byte)</option></select></label>
        </div>
        <div class="w-kpis">
          <div class="w-kpi"><div class="w-kpi-label">总参数量（不含词表）</div><div class="w-kpi-val" data-k1>—</div></div>
          <div class="w-kpi"><div class="w-kpi-label">bf16 权重显存</div><div class="w-kpi-val" data-k2>—</div></div>
          <div class="w-kpi"><div class="w-kpi-label">KV Cache 总显存</div><div class="w-kpi-val" data-k3>—</div></div>
          <div class="w-kpi"><div class="w-kpi-label">Attention FLOPs 占比</div><div class="w-kpi-val" data-k4>—</div></div>
        </div>
        <div class="w-note" data-note></div>
      `;
      let curKey = 'llama70b';
      const sEl = el.querySelector('[data-s]'), bEl = el.querySelector('[data-b]'), kvEl = el.querySelector('[data-kvb]');
      const vs = el.querySelector('[data-vs]'), vb = el.querySelector('[data-vb]'), note = el.querySelector('[data-note]');
      const [k1, k2, k3, k4] = ['k1', 'k2', 'k3', 'k4'].map(k => el.querySelector(`[data-${k}]`));
      function draw() {
        const m = MODELS[curKey], S = +sEl.value, B = +bEl.value, kvB = +kvEl.value;
        vs.textContent = S.toLocaleString(); vb.textContent = B;
        // SwiGLU FFN = 3*D*F; Attn = 2*D*(N*H) + 2*D*(K*H)
        const perLayer = 3 * m.D * m.F + 2 * m.D * (m.N * m.H) + 2 * m.D * (m.K * m.H);
        const params = m.L * perLayer;
        const wtGB = (params * 2) / 1e9;
        // KV cache = 2 * B * S * L * K * H * kvB
        const kvGB = (2 * B * S * m.L * m.K * m.H * kvB) / 1e9;
        // Forward FLOPs per token: linear ~ 2*params; attention ~ 2 * L * 2 * S * N * H (Q@K^T + A@V)
        const linFlops = 2 * params;
        const attnFlops = 4 * m.L * S * m.N * m.H;
        const attnPct = (attnFlops / (linFlops + attnFlops)) * 100;
        k1.textContent = `${(params / 1e9).toFixed(1)} B`;
        k2.textContent = `${wtGB.toFixed(1)} GB`;
        k3.textContent = `${kvGB.toFixed(1)} GB`;
        k4.textContent = `${attnPct.toFixed(1)}%`;
        note.textContent = `${m.name}（L=${m.L}, D=${m.D}, F=${m.F}, GQA ${m.N}→${m.K}）：因为采用了 GQA（KV 头数缩小 ${m.N / m.K}×），每条 ${S} 长度序列的 KV Cache 仅占 ${(kvGB / B).toFixed(2)} GB；但在长上下文（如 64K–128K）下，Attention 的二次方计算与 KV 显存依然会迅速反超权重！`;
      }
      el.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', () => {
        curKey = b.dataset.m;
        el.querySelectorAll('[data-m]').forEach(x => x.classList.toggle('active', x === b));
        draw();
      }));
      [sEl, bEl].forEach(x => x.addEventListener('input', draw)); kvEl.addEventListener('change', draw); draw();
    },

    // --------------------------------------------------------
    // Part 5 & 6: Training Parallelism Memory & Comms Explorer
    // --------------------------------------------------------
    'training-parallelism'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互演示 · 训练并行策略显存与通信对比（纯 DP / FSDP / TP / 混合 FSDP+TP）</div>
          <span class="w-badge" style="background:var(--primary-soft);color:var(--primary);">70B 模型 · TPU v5p (95GB/卡)</span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>总芯片数 N</span><span class="w-val" data-vn>256 chips</span></span><input type="range" min="5" max="11" step="1" value="8" data-n /></label>
          <label class="w-field"><span class="w-field-row"><span>TP 切分度 Y</span><span class="w-val" data-vy>8</span></span><input type="range" min="0" max="5" step="1" value="3" data-y /></label>
          <label class="w-field"><span class="w-field-row"><span>全局 Token Batch</span><span class="w-val" data-vb>4.0M</span></span><input type="range" min="18" max="24" step="1" value="22" data-b /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
        <div class="w-note" data-note></div>
      `;
      const nEl = el.querySelector('[data-n]'), yEl = el.querySelector('[data-y]'), bEl = el.querySelector('[data-b]');
      const vn = el.querySelector('[data-vn]'), vy = el.querySelector('[data-vy]'), vb = el.querySelector('[data-vb]');
      const kpis = el.querySelector('[data-kpis]'), note = el.querySelector('[data-note]');
      function draw() {
        const N = 1 << +nEl.value, Y = Math.min(N, 1 << +yEl.value), X = N / Y;
        const Bglob = 1 << +bEl.value;
        vn.textContent = `${N} chips`; vy.textContent = `${Y} (FSDP X=${X})`; vb.textContent = `${(Bglob / 1e6).toFixed(2)}M`;
        // 70B params: AdamW training state = 16 bytes/param (bf16 wt 2 + fp32 master 4 + m 4 + v 4 + grad 2)
        const totalStateGB = (70e9 * 16) / 1e9; // 1120 GB
        const memDP = totalStateGB; // replicated!
        const memFSDP = totalStateGB / N;
        const memTP = totalStateGB / Y;
        const memMix = totalStateGB / (X * Y);
        const localB = Bglob / X;
        const fRatio = (localB) / 2550; // FSDP compute/comms rough indicator
        kpis.innerHTML = [
          { t: '纯 DP 参数+优化器/卡', v: `${memDP.toFixed(0)} GB`, c: 'var(--danger)', s: '直接 OOM！' },
          { t: `纯 TP (Y=${Y}) /卡`, v: `${memTP.toFixed(0)} GB`, c: memTP > 95 ? 'var(--danger)' : 'var(--warning)', s: memTP > 95 ? '仍超 95GB！' : '可装下但跨卡受限' },
          { t: `混合 FSDP(${X})×TP(${Y})`, v: `${memMix.toFixed(1)} GB`, c: 'var(--success)', s: '权重零冗余！' },
          { t: '每副本局部 Batch', v: `${(localB / 1024).toFixed(1)}K tok`, c: fRatio >= 1 ? 'var(--success)' : 'var(--warning)', s: fRatio >= 1 ? '通信易掩盖' : '偏小，需增大 Batch' }
        ].map(o => `<div class="w-kpi"><div class="w-kpi-label">${o.t}</div><div class="w-kpi-val" style="color:${o.c}">${o.v}</div><div style="font-size:0.72rem;color:var(--text-muted);">${o.s}</div></div>`).join('');
        note.textContent = `70B 模型完整训练状态（权重+梯度+AdamW 优化器）约占 1.12 TB。纯数据并行每卡复制一份必然 OOM；通过 FSDP(X=${X}) × TP(Y=${Y}) 混合分片，每卡静态显存骤降至 ${memMix.toFixed(1)} GB，留出充足空间给激活值！`;
      }
      [nEl, yEl, bEl].forEach(x => x.addEventListener('input', draw)); draw();
    },

    // --------------------------------------------------------
    // Part 7 & 8: Inference Prefill vs Decode & LLaMA-3 70B Serving
    // --------------------------------------------------------
    'inference-sim'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互演示 · LLaMA 3-70B 推理延迟与吞吐模拟器（TPU v5e × 8 卡）</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span>权重与 KV 精度</span><select data-prec><option value="2">bf16 (2 Bytes, 140 GB 权重)</option><option value="1" selected>int8 / W8A8 (1 Byte, 70 GB 权重)</option><option value="0.5">int4 / W4A16 (0.5 Byte, 35 GB 权重)</option></select></label>
          <label class="w-field"><span class="w-field-row"><span>并发请求数 Batch B</span><span class="w-val" data-vb>32</span></span><input type="range" min="1" max="256" step="1" value="32" data-b /></label>
          <label class="w-field"><span class="w-field-row"><span>上下文长度 S</span><span class="w-val" data-vs>4096</span></span><input type="range" min="512" max="32768" step="512" value="4096" data-s /></label>
        </div>
        <div class="w-kpis">
          <div class="w-kpi"><div class="w-kpi-label">单步 Decode 延迟 (TPOT)</div><div class="w-kpi-val" data-k1>—</div></div>
          <div class="w-kpi"><div class="w-kpi-label">单用户生成速度</div><div class="w-kpi-val" data-k2>—</div></div>
          <div class="w-kpi"><div class="w-kpi-label">总系统吞吐</div><div class="w-kpi-val" data-k3>—</div></div>
          <div class="w-kpi"><div class="w-kpi-label">总显存（权重+KV）</div><div class="w-kpi-val" data-k4>—</div></div>
        </div>
        <div class="w-note" data-note></div>
      `;
      const pEl = el.querySelector('[data-prec]'), bEl = el.querySelector('[data-b]'), sEl = el.querySelector('[data-s]');
      const vb = el.querySelector('[data-vb]'), vs = el.querySelector('[data-vs]'), badge = el.querySelector('[data-badge]'), note = el.querySelector('[data-note]');
      const [k1, k2, k3, k4] = ['k1', 'k2', 'k3', 'k4'].map(k => el.querySelector(`[data-${k}]`));
      function draw() {
        const bytesPerParam = +pEl.value, B = +bEl.value, S = +sEl.value;
        vb.textContent = B; vs.textContent = S.toLocaleString();
        const chips = 8, totalHbmGB = chips * 16; // 128 GB on 8x TPU v5e
        const totalBW = chips * 820e9; // 6.56 TB/s
        const totalPeak = chips * (bytesPerParam === 1 ? 394e12 : 197e12);
        const params = 70e9;
        const wtBytes = params * bytesPerParam;
        // LLaMA 3-70B KV: 2 * L(80) * K(8) * H(128) = 163,840 elems/token
        const kvBytes = B * S * 163840 * Math.max(1, bytesPerParam);
        const memGB = (wtBytes + kvBytes) / 1e9;
        const flops = 2 * B * params;
        const tMath = flops / totalPeak;
        const tComms = (wtBytes + kvBytes) / totalBW;
        const tpot = Math.max(tMath, tComms);
        const oom = memGB > totalHbmGB;
        const isComp = tMath >= tComms;

        k1.textContent = `${(tpot * 1000).toFixed(1)} ms`;
        k2.textContent = `${(1 / tpot).toFixed(1)} tok/s`;
        k3.textContent = `${(B / tpot).toFixed(0)} tok/s`;
        k4.style.color = oom ? 'var(--danger)' : 'var(--text)';
        k4.textContent = `${memGB.toFixed(1)} / ${totalHbmGB} GB`;

        badge.style.color = oom ? 'var(--danger)' : (isComp ? 'var(--success)' : 'var(--warning)');
        badge.style.background = oom ? 'var(--danger-soft)' : (isComp ? 'var(--success-soft)' : 'var(--warning-soft)');
        badge.textContent = oom ? '显存溢出 OOM！需降精度或增卡' : (isComp ? 'Compute-Bound（吞吐吃满）' : 'Memory-Bound（带宽主导）');
        note.textContent = `在 8×TPU v5e（总 HBM 128 GB、聚合带宽 6.56 TB/s）上：权重占 ${(wtBytes / 1e9).toFixed(1)} GB，KV Cache 占 ${(kvBytes / 1e9).toFixed(1)} GB。增大 Batch B 能显著提高总吞吐，但在触及显存墙或 KV 搬运瓶颈后，单用户延迟（TPOT）开始上升。`;
      }
      pEl.addEventListener('change', draw); bEl.addEventListener('input', draw); sEl.addEventListener('input', draw); draw();
    },

    // --------------------------------------------------------
    // Part 10: JAX NamedSharding / PartitionSpec Visualizer
    // --------------------------------------------------------
    'jax-sharding'(el) {
      const SPECS = [
        { key: 'xy',   code: "P('x', 'y')",    desc: '2D 全分片：行按 x 切 2 份，列按 y 切 4 份，每张卡仅存 1/8 张量！' },
        { key: 'x_',   code: "P('x', None)",   desc: '仅按 x 切行：同一行内 4 张卡（y 轴）完整复制相同分片（类似纯数据并行）。' },
        { key: '_y',   code: "P(None, 'y')",   desc: '仅按 y 切列：同一列内 2 张卡（x 轴）完整复制相同分片（类似张量并行）。' },
        { key: '__',   code: "P(None, None)",  desc: '完全复制（Replicated）：8 张卡每张都保存完整的 [8, 8] 张量。' }
      ];
      let cur = 'xy';
      const COLORS = ['#2563eb', '#16a34a', '#d97706', '#dc2626', '#7c3aed', '#0891b2', '#db2777', '#65a30d'];
      function render() {
        const s = SPECS.find(x => x.key === cur);
        let cells = '';
        for (let x = 0; x < 2; x++) {
          for (let y = 0; y < 4; y++) {
            const dev = x * 4 + y;
            let slice = '';
            if (cur === 'xy') slice = `A[${x * 4}:${(x + 1) * 4}, ${y * 2}:${(y + 1) * 2}]`;
            if (cur === 'x_') slice = `A[${x * 4}:${(x + 1) * 4}, 0:8]`;
            if (cur === '_y') slice = `A[0:8, ${y * 2}:${(y + 1) * 2}]`;
            if (cur === '__') slice = `A[0:8, 0:8]`;
            const colorIdx = cur === 'xy' ? dev : (cur === 'x_' ? x : (cur === '_y' ? y : 0));
            cells += `
              <div style="border:2px solid ${COLORS[colorIdx]};background:color-mix(in srgb, ${COLORS[colorIdx]} 10%, var(--bg));border-radius:8px;padding:0.55rem;text-align:center;">
                <div style="font-size:0.72rem;color:var(--text-muted);font-family:monospace;">TPU ${dev} (x=${x}, y=${y})</div>
                <div style="font-family:monospace;font-weight:700;font-size:0.82rem;margin-top:0.2rem;color:${COLORS[colorIdx]};">${slice}</div>
              </div>
            `;
          }
        }
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互演示 · JAX NamedSharding 在 2×4 Mesh（x=2, y=4）上的分片布局</div>
            <div class="w-btn-group">
              ${SPECS.map(sp => `<button type="button" class="w-btn ${sp.key === cur ? 'active' : ''}" data-sp="${sp.key}">${sp.code}</button>`).join('')}
            </div>
          </div>
          <div style="font-size:0.82rem;margin-bottom:0.65rem;color:var(--text-muted);">原张量 <code style="font-family:monospace;">A.shape = (8, 8)</code> · 相同颜色表示存储同一份数据副本：</div>
          <div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:0.55rem;">${cells}</div>
          <div class="w-note"><strong>${s.code}</strong>：${s.desc}</div>
        `;
        el.querySelectorAll('[data-sp]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.sp; render(); }));
      }
      render();
    },

    // --------------------------------------------------------
    // Part 12: GPU vs TPU Hardware Roofline Comparator
    // --------------------------------------------------------
    'gpu-vs-tpu'(el) {
      const DEVS = [
        { name: 'NVIDIA H100 SXM', kind: 'GPU', bf16: 989,  fp8: 1979, hbmGB: 80,  hbmBW: 3350, netBW: 450, netType: 'NVLink4 (单向)' },
        { name: 'NVIDIA B200 SXM', kind: 'GPU', bf16: 2250, fp8: 4500, hbmGB: 192, hbmBW: 8000, netBW: 900, netType: 'NVLink5 (单向)' },
        { name: 'Google TPU v5e',  kind: 'TPU', bf16: 197,  fp8: 394,  hbmGB: 16,  hbmBW: 820,  netBW: 180, netType: 'ICI 4×45 GB/s' },
        { name: 'Google TPU v5p',  kind: 'TPU', bf16: 459,  fp8: 918,  hbmGB: 95,  hbmBW: 2765, netBW: 540, netType: 'ICI 6×90 GB/s' },
        { name: 'Google TPU v6e',  kind: 'TPU', bf16: 918,  fp8: 1836, hbmGB: 32,  hbmBW: 1640, netBW: 360, netType: 'ICI 4×90 GB/s' }
      ];
      let prec = 'bf16';
      function render() {
        const maxFlop = Math.max(...DEVS.map(d => d[prec]));
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互对比 · NVIDIA GPU vs Google TPU 关键屋顶线指标</div>
            <div class="w-btn-group">
              <button type="button" class="w-btn ${prec === 'bf16' ? 'active' : ''}" data-p="bf16">bf16 稠密算力</button>
              <button type="button" class="w-btn ${prec === 'fp8' ? 'active' : ''}" data-p="fp8">fp8 / int8 算力</button>
            </div>
          </div>
          <div class="table-wrap" style="margin:0;">
            <table>
              <thead>
                <tr><th>加速器</th><th>峰值算力 (${prec})</th><th>HBM 容量 / 带宽</th><th>临界拐点 I*</th><th>片间互联总带宽</th></tr>
              </thead>
              <tbody>
                ${DEVS.map(d => {
                  const fl = d[prec], ridge = (fl * 1000) / d.hbmBW;
                  const pct = (fl / maxFlop) * 100;
                  const col = d.kind === 'GPU' ? 'var(--success)' : 'var(--primary)';
                  return `<tr>
                    <td><strong>${d.name}</strong></td>
                    <td>
                      <div style="font-family:monospace;font-weight:700;">${fl} TF/s</div>
                      <div style="height:6px;background:var(--bg-subtle);border-radius:3px;margin-top:3px;overflow:hidden;"><div style="width:${pct}%;height:100%;background:${col};"></div></div>
                    </td>
                    <td style="font-family:monospace;">${d.hbmGB} GB / ${(d.hbmBW / 1000).toFixed(2)} TB/s</td>
                    <td style="font-family:monospace;font-weight:700;color:${col};">${ridge.toFixed(0)} OPs/B</td>
                    <td style="font-size:0.8rem;">${d.netBW} GB/s <span style="color:var(--text-muted);">(${d.netType})</span></td>
                  </tr>`;
                }).join('')}
              </tbody>
            </table>
          </div>
          <div class="w-note">说明：GPU 算力已剔除 2:4 结构化稀疏虚标（取真实稠密峰值）。可以看到不同芯片虽然绝对体量相差数倍，但 <code>bf16</code> 临界拐点大多落在 <strong>240–560 FLOPs/byte</strong> 区间！</div>
        `;
        el.querySelectorAll('[data-p]').forEach(b => b.addEventListener('click', () => { prec = b.dataset.p; render(); }));
      }
      render();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('.interactive-widget[data-widget]').forEach(el => {
      const fn = REGISTRY[el.dataset.widget];
      if (fn) {
        try { fn(el); } catch (e) { console.error('Widget error:', el.dataset.widget, e); }
      }
    });
  });
})();
