(() => {
  const host = document.getElementById('canary');
  const kit = window.kit;
  if (!host || !kit) return;

  const { API, el, svg, num, short, showTip, hideTip, LANG } = kit;
  const langCode = String(LANG || document.documentElement.lang || 'en').slice(0, 2).toLowerCase();

  const COPY = {
    en: {
      heading: 'Experimental candidates',
      lead: 'Candidate models train alongside {canonical} on eligible solo volunteers. A candidate that outperforms the live model can be promoted to become the new main run.',
      pausedLead: 'Canary routing is currently paused; existing candidate snapshots remain visible below.',
      canonical: 'Main ({ver})',
      trafficWindow: 'Observed across the last {n} tasks',
      trafficTarget: 'target {pct}%',
      avgLoss: 'Training loss',
      avgLossSub: 'between {n} words',
      heldout: 'Held-out eval',
      heldoutPending: 'Not evaluated yet',
      changes: 'Model changes',
      tokens: 'Tokens processed',
      share: 'Traffic share',
      observedShare: '{pct}% observed',
      clients: 'Active volunteers',
      clientsSub: '{leases} leased · {tasks} running',
      submissionsSub: '{ok} accepted',
      hfLink: 'Hugging Face',
      chartCandidate: 'Candidate loss',
      chartCanonRef: 'Main latest ({v})',
      chartEvalRef: 'Held-out eval ({v})',
      chartCaptionRounds: 'Average training loss per completed candidate round (lower is better).',
      chartCaptionPools: 'Accepted solo task losses while the candidate builds its first rounds (lower is better).',
      chartCaptionRecent: 'Recent accepted training losses (lower is better).',
      chartEmpty: 'Waiting for the first accepted candidate submissions to plot a loss curve.',
      tipRound: 'Round {r}',
      tipTask: 'Task #{i}',
      tipLoss: 'Loss {v} ({w} words)',
      tipStep: 'Step {s}',
      promotedNote: 'Latest promotion: {track} ({ver}) became the main run after {tokens} tokens.',
      st_active: 'Active',
      st_paused: 'Paused',
      st_draining: 'Draining',
      st_promoting: 'Promoting',
      st_promoted: 'Promoted',
      st_initializing: 'Initialising',
      st_retired: 'Retired',
    },
    pt: {
      heading: 'Candidatos experimentais',
      lead: 'Modelos candidatos treinam em paralelo com {canonical} em voluntários elegíveis em modo solo. Um candidato melhor do que o modelo principal pode ser promovido.',
      pausedLead: 'O encaminhamento canário está em pausa; os registos dos candidatos continuam visíveis abaixo.',
      canonical: 'Principal ({ver})',
      trafficWindow: 'Observado nas últimas {n} tarefas',
      trafficTarget: 'alvo {pct}%',
      avgLoss: 'Perda de treino',
      avgLossSub: 'entre {n} palavras',
      heldout: 'Avaliação reservada',
      heldoutPending: 'Ainda não avaliado',
      changes: 'Alterações ao modelo',
      tokens: 'Tokens processados',
      share: 'Quota de tráfego',
      observedShare: '{pct}% observado',
      clients: 'Voluntários ativos',
      clientsSub: '{leases} atribuídos · {tasks} em curso',
      submissionsSub: '{ok} aceites',
      hfLink: 'Hugging Face',
      chartCandidate: 'Perda do candidato',
      chartCanonRef: 'Principal atual ({v})',
      chartEvalRef: 'Avaliação reservada ({v})',
      chartCaptionRounds: 'Perda média de treino por ronda concluída do candidato (menor é melhor).',
      chartCaptionPools: 'Perdas de tarefas solo aceites enquanto o candidato completa as primeiras rondas.',
      chartCaptionRecent: 'Perdas de treino recentes aceites (menor é melhor).',
      chartEmpty: 'A aguardar as primeiras submissões aceites do candidato para traçar a curva.',
      tipRound: 'Ronda {r}',
      tipTask: 'Tarefa #{i}',
      tipLoss: 'Perda {v} ({w} palavras)',
      tipStep: 'Passo {s}',
      promotedNote: 'Última promoção: {track} ({ver}) passou a modelo principal após {tokens} tokens.',
      st_active: 'Ativo',
      st_paused: 'Em pausa',
      st_draining: 'A drenar',
      st_promoting: 'A promover',
      st_promoted: 'Promovido',
      st_initializing: 'A iniciar',
      st_retired: 'Retirado',
    },
    es: {
      heading: 'Candidatos experimentales',
      lead: 'Los modelos candidatos entrenan junto a {canonical} en voluntarios elegibles en modo individual. Un candidato que supere al modelo principal puede ser promovido.',
      pausedLead: 'El enrutamiento canario está en pausa; las instantáneas de los candidatos siguen visibles abajo.',
      canonical: 'Principal ({ver})',
      trafficWindow: 'Observado en las últimas {n} tareas',
      trafficTarget: 'objetivo {pct}%',
      avgLoss: 'Pérdida de entrenamiento',
      avgLossSub: 'entre {n} palabras',
      heldout: 'Evaluación reservada',
      heldoutPending: 'Aún sin evaluar',
      changes: 'Cambios al modelo',
      tokens: 'Tokens procesados',
      share: 'Cuota de tráfico',
      observedShare: '{pct}% observado',
      clients: 'Voluntarios activos',
      clientsSub: '{leases} asignados · {tasks} en curso',
      submissionsSub: '{ok} aceptadas',
      hfLink: 'Hugging Face',
      chartCandidate: 'Pérdida del candidato',
      chartCanonRef: 'Principal actual ({v})',
      chartEvalRef: 'Evaluación reservada ({v})',
      chartCaptionRounds: 'Pérdida media por ronda completada del candidato (cuanto más baja, mejor).',
      chartCaptionPools: 'Pérdidas de tareas individuales aceptadas mientras el candidato completa sus primeras rondas.',
      chartCaptionRecent: 'Pérdidas de entrenamiento recientes aceptadas (cuanto más baja, mejor).',
      chartEmpty: 'Esperando los primeros envíos aceptados del candidato para dibujar la curva.',
      tipRound: 'Ronda {r}',
      tipTask: 'Tarea #{i}',
      tipLoss: 'Pérdida {v} ({w} palabras)',
      tipStep: 'Paso {s}',
      promotedNote: 'Última promoción: {track} ({ver}) pasó a ser el modelo principal tras {tokens} tokens.',
      st_active: 'Activo',
      st_paused: 'En pausa',
      st_draining: 'Drenando',
      st_promoting: 'Promoviendo',
      st_promoted: 'Promovido',
      st_initializing: 'Inicializando',
      st_retired: 'Retirado',
    },
    fr: {
      heading: 'Candidats expérimentaux',
      lead: 'Des modèles candidats s’entraînent en parallèle de {canonical} sur des volontaires solo éligibles. Un candidat plus performant que le modèle principal peut être promu.',
      pausedLead: 'Le routage canari est en pause ; les instantanés des candidats restent visibles ci-dessous.',
      canonical: 'Principal ({ver})',
      trafficWindow: 'Observé sur les {n} dernières tâches',
      trafficTarget: 'cible {pct} %',
      avgLoss: 'Perte d’entraînement',
      avgLossSub: 'entre {n} mots',
      heldout: 'Évaluation hors échantillon',
      heldoutPending: 'Pas encore évalué',
      changes: 'Modifications du modèle',
      tokens: 'Tokens traités',
      share: 'Part de trafic',
      observedShare: '{pct} % observé',
      clients: 'Volontaires actifs',
      clientsSub: '{leases} alloués · {tasks} en cours',
      submissionsSub: '{ok} acceptées',
      hfLink: 'Hugging Face',
      chartCandidate: 'Perte du candidat',
      chartCanonRef: 'Principal actuel ({v})',
      chartEvalRef: 'Évaluation ({v})',
      chartCaptionRounds: 'Perte moyenne par tour terminé du candidat (plus elle est basse, mieux c’est).',
      chartCaptionPools: 'Pertes des tâches solo acceptées pendant les premiers tours du candidat.',
      chartCaptionRecent: 'Pertes d’entraînement récentes acceptées (plus elle est basse, mieux c’est).',
      chartEmpty: 'En attente des premières soumissions acceptées du candidat pour tracer la courbe.',
      tipRound: 'Tour {r}',
      tipTask: 'Tâche n°{i}',
      tipLoss: 'Perte {v} ({w} mots)',
      tipStep: 'Étape {s}',
      promotedNote: 'Dernière promotion : {track} ({ver}) est devenu le modèle principal après {tokens} tokens.',
      st_active: 'Actif',
      st_paused: 'En pause',
      st_draining: 'En fin de cycle',
      st_promoting: 'Promotion',
      st_promoted: 'Promu',
      st_initializing: 'Initialisation',
      st_retired: 'Retiré',
    },
    de: {
      heading: 'Experimentelle Kandidaten',
      lead: 'Kandidatenmodelle trainieren parallel zu {canonical} auf berechtigten Solo-Clients. Ein Kandidat, der das Hauptmodell übertrifft, kann zum neuen Hauptlauf befördert werden.',
      pausedLead: 'Canary-Routing ist derzeit pausiert; vorhandene Kandidatenstände bleiben unten sichtbar.',
      canonical: 'Hauptmodell ({ver})',
      trafficWindow: 'Beobachtet in den letzten {n} Aufgaben',
      trafficTarget: 'Ziel {pct} %',
      avgLoss: 'Trainingsverlust',
      avgLossSub: 'zwischen {n} Wörtern',
      heldout: 'Held-out-Auswertung',
      heldoutPending: 'Noch nicht ausgewertet',
      changes: 'Modelländerungen',
      tokens: 'Verarbeitete Tokens',
      share: 'Traffic-Anteil',
      observedShare: '{pct} % beobachtet',
      clients: 'Aktive Clients',
      clientsSub: '{leases} zugewiesen · {tasks} aktiv',
      submissionsSub: '{ok} akzeptiert',
      hfLink: 'Hugging Face',
      chartCandidate: 'Kandidatenverlust',
      chartCanonRef: 'Hauptmodell ({v})',
      chartEvalRef: 'Held-out-Eval ({v})',
      chartCaptionRounds: 'Durchschnittlicher Trainingsverlust pro abgeschlossener Runde (niedriger ist besser).',
      chartCaptionPools: 'Akzeptierte Solo-Aufgabenverluste während der ersten Runden des Kandidaten.',
      chartCaptionRecent: 'Jüngste akzeptierte Trainingsverluste (niedriger ist besser).',
      chartEmpty: 'Warte auf die ersten akzeptierten Einreichungen des Kandidaten.',
      tipRound: 'Runde {r}',
      tipTask: 'Aufgabe #{i}',
      tipLoss: 'Verlust {v} ({w} Wörter)',
      tipStep: 'Schritt {s}',
      promotedNote: 'Letzte Beförderung: {track} ({ver}) wurde nach {tokens} Tokens zum Hauptmodell.',
      st_active: 'Aktiv',
      st_paused: 'Pausiert',
      st_draining: 'Läuft aus',
      st_promoting: 'Wird befördert',
      st_promoted: 'Befördert',
      st_initializing: 'Initialisiert',
      st_retired: 'Beendet',
    },
    zh: {
      heading: '实验候选模型',
      lead: '候选模型会在符合条件的单机志愿者上与 {canonical} 并行训练。表现优于主模型的候选者可晋升为新的主训练任务。',
      pausedLead: '灰度分流当前已暂停，下方仍保留现有候选模型快照。',
      canonical: '主模型（{ver}）',
      trafficWindow: '最近 {n} 个任务的实测占比',
      trafficTarget: '目标 {pct}%',
      avgLoss: '训练损失',
      avgLossSub: '相当于在 {n} 个词间选择',
      heldout: '留出集评估',
      heldoutPending: '尚未评估',
      changes: '模型更新步数',
      tokens: '已处理 Token',
      share: '流量占比',
      observedShare: '实测 {pct}%',
      clients: '活跃志愿者',
      clientsSub: '{leases} 租约 · {tasks} 运行中',
      submissionsSub: '已接受 {ok} 次',
      hfLink: 'Hugging Face',
      chartCandidate: '候选模型损失',
      chartCanonRef: '主模型最新（{v}）',
      chartEvalRef: '留出集评估（{v}）',
      chartCaptionRounds: '候选模型每个已完成轮次的平均训练损失（越低越好）。',
      chartCaptionPools: '候选模型早期轮次中已接受单机任务的训练损失（越低越好）。',
      chartCaptionRecent: '近期已接受训练损失（越低越好）。',
      chartEmpty: '正在等待候选模型的首批已接受提交以绘制损失曲线。',
      tipRound: '第 {r} 轮',
      tipTask: '任务 #{i}',
      tipLoss: '损失 {v}（{w} 词）',
      tipStep: '第 {s} 步',
      promotedNote: '最近晋升：{track}（{ver}）在训练 {tokens} 个 Token 后成为主模型。',
      st_active: '运行中',
      st_paused: '已暂停',
      st_draining: '排空中',
      st_promoting: '晋升中',
      st_promoted: '已晋升',
      st_initializing: '初始化中',
      st_retired: '已退役',
    },
    ja: {
      heading: '実験候補モデル',
      lead: '候補モデルは対象となる単独ボランティア上で {canonical} と並行して学習します。現行モデルを上回った候補は新しいメインモデルに昇格できます。',
      pausedLead: 'カナリア配信は現在一時停止中ですが、既存の候補スナップショットは以下に引き続き表示されます。',
      canonical: 'メイン ({ver})',
      trafficWindow: '直近 {n} タスクの実測',
      trafficTarget: '目標 {pct}%',
      avgLoss: '学習損失',
      avgLossSub: '{n} 語から選ぶ迷い',
      heldout: '評価損失',
      heldoutPending: '未評価',
      changes: 'モデル更新数',
      tokens: '処理トークン数',
      share: '割当比率',
      observedShare: '実測 {pct}%',
      clients: '稼働ボランティア',
      clientsSub: '割当 {leases} · 実行中 {tasks}',
      submissionsSub: '承認 {ok} 件',
      hfLink: 'Hugging Face',
      chartCandidate: '候補モデルの損失',
      chartCanonRef: 'メイン最新 ({v})',
      chartEvalRef: '評価損失 ({v})',
      chartCaptionRounds: '候補モデルの完了ラウンドごとの平均学習損失（低いほど良好）。',
      chartCaptionPools: '初期ラウンド中に承認された単独タスクの学習損失（低いほど良好）。',
      chartCaptionRecent: '直近の承認済み学習損失（低いほど良好）。',
      chartEmpty: '損失曲線を表示するための最初の承認済み提出を待っています。',
      tipRound: 'ラウンド {r}',
      tipTask: 'タスク #{i}',
      tipLoss: '損失 {v}（{w} 語）',
      tipStep: 'ステップ {s}',
      promotedNote: '直近の昇格: {track} ({ver}) が {tokens} トークン学習後にメインモデルへ昇格しました。',
      st_active: '稼働中',
      st_paused: '一時停止',
      st_draining: '終了処理中',
      st_promoting: '昇格中',
      st_promoted: '昇格済み',
      st_initializing: '初期化中',
      st_retired: '終了',
    },
  };

  const dict = COPY[langCode] || COPY.en;
  const msg = (key, vars) => {
    const raw = dict[key] ?? COPY.en[key] ?? key;
    return vars ? raw.replace(/\{(\w+)\}/g, (_, k) => (vars[k] ?? '')) : raw;
  };

  const SAFE_HF_REPO = /^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*$/;
  const STATUS_ORDER = { active: 0, promoting: 1, draining: 2, paused: 3, initializing: 4, promoted: 5, retired: 6 };
  const hasOwn = (obj, key) => obj != null && Object.prototype.hasOwnProperty.call(obj, key);
  const optNum = v => {
    if (v == null || v === '' || typeof v === 'boolean') return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  };
  const optPos = v => {
    const n = optNum(v);
    return n !== null && n > 0 ? n : null;
  };
  const clamp01 = v => {
    const n = optNum(v);
    return n === null ? 0 : Math.max(0, Math.min(1, n));
  };
  const setAttrs = (node, attrs) => {
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    return node;
  };

  let lastStatus = null;
  let selectedTrackId = null;
  const historyCache = new Map();
  let activeChartCleanup = null;
  let activeChartHost = null;
  let historyReqSeq = 0;

  const clearSection = () => {
    if (activeChartCleanup) {
      activeChartCleanup();
      activeChartCleanup = null;
    }
    activeChartHost = null;
    lastStatus = null;
    host.hidden = true;
    host.replaceChildren();
  };

  const fmtTokens = n => {
    const v = optPos(n);
    if (v === null) return '0';
    if (window.CrowdRates && typeof window.CrowdRates.compactTokens === 'function') {
      return window.CrowdRates.compactTokens(v, num);
    }
    return short(v);
  };

  const fmtPct = frac => {
    const n = optNum(frac);
    const v = n === null ? 0 : n * 100;
    if (v < 0) return '0';
    return v >= 10 || Math.abs(v - Math.round(v)) < 0.05 ? String(Math.round(v)) : v.toFixed(1);
  };

  const fmtWords = loss => {
    const v = optPos(loss);
    if (v === null || v > 20) return '–';
    return num(Math.round(Math.exp(v)));
  };

  const visibleTracksOf = data => {
    const list = Array.isArray(data && data.tracks) ? data.tracks : [];
    return list
      .filter(t => t && typeof t.trackId === 'string' && t.trackId)
      .filter(t => t.status !== 'retired' || !!data.enabled)
      .slice()
      .sort((a, b) => (STATUS_ORDER[a.status] ?? 9) - (STATUS_ORDER[b.status] ?? 9));
  };

  const fetchJson = async path => {
    try {
      const r = await fetch(API + path, { signal: AbortSignal.timeout(15000) });
      if (!r.ok) return { ok: false, status: r.status, data: null };
      return { ok: true, status: r.status, data: await r.json() };
    } catch {
      return { ok: false, status: 0, data: null };
    }
  };

  const buildSeries = (track, hist) => {
    const rounds = Array.isArray(hist && hist.rounds)
      ? hist.rounds.filter(r => r && optPos(r.loss) !== null)
      : [];
    if (rounds.length >= 2) {
      return {
        kind: 'rounds',
        points: rounds.map((r, i) => ({
          i,
          y: Number(r.loss),
          label: msg('tipRound', { r: optNum(r.round) !== null ? num(Number(r.round)) : i + 1 }),
          step: optNum(r.step),
          ts: r.ts,
        })),
      };
    }
    const pools = Array.isArray(hist && hist.pools)
      ? hist.pools.filter(p => p && optPos(p.loss) !== null)
      : [];
    if (pools.length >= 2) {
      return {
        kind: 'pools',
        points: pools.map((p, i) => ({
          i,
          y: Number(p.loss),
          label: msg('tipTask', { i: i + 1 }),
          step: optNum(p.step),
          ts: p.ts,
        })),
      };
    }
    const recent = Array.isArray(track && track.lossHistory)
      ? track.lossHistory.map(optPos).filter(v => v !== null)
      : [];
    if (recent.length >= 2) {
      return {
        kind: 'recent',
        points: recent.map((y, i) => ({
          i,
          y,
          label: msg('tipTask', { i: i + 1 }),
          step: null,
          ts: null,
        })),
      };
    }
    return { kind: 'empty', points: [] };
  };

  const mountChart = (container, track, canonical, hist) => {
    if (activeChartCleanup) {
      activeChartCleanup();
      activeChartCleanup = null;
    }
    container.replaceChildren();
    const series = buildSeries(track, hist);
    if (series.points.length < 2) {
      container.append(el('p', { className: 'can-empty' }, msg('chartEmpty')));
      return;
    }

    const canonLoss = optPos(canonical && canonical.lastLoss);
    const hasCanonRef = canonLoss !== null;
    const evalLoss = optPos(track && track.heldoutEval && track.heldoutEval.loss);
    const hasEvalRef = evalLoss !== null;

    const keyList = el('ul', { className: 'can-chart-key' });
    keyList.append(el('li', {}, el('span', { className: 'can-line-swatch' }), msg('chartCandidate')));
    if (hasCanonRef) {
      keyList.append(el('li', {}, el('span', { className: 'can-line-swatch canon' }),
        msg('chartCanonRef', { v: canonLoss.toFixed(2) })));
    }
    if (hasEvalRef) {
      keyList.append(el('li', {}, el('span', { className: 'can-line-swatch eval' }),
        msg('chartEvalRef', { v: evalLoss.toFixed(2) })));
    }
    container.append(keyList);

    const wrap = setAttrs(el('div', { className: 'can-chart', tabIndex: 0 }), {
      role: 'region',
      'aria-label': msg('chartCandidate'),
    });
    container.append(wrap);

    const capKey = series.kind === 'rounds' ? 'chartCaptionRounds'
      : (series.kind === 'pools' ? 'chartCaptionPools' : 'chartCaptionRecent');
    container.append(el('p', { className: 'live' }, msg(capKey)));

    const pts = series.points;
    const H = 270, L = 40, R = 64, T = 14, B = 28;
    const vals = pts.map(p => p.y);
    let yMin = Math.min(...vals);
    let yMax = Math.max(...vals);
    if (hasCanonRef && canonLoss >= yMin * 0.65 && canonLoss <= yMax * 1.35) {
      yMin = Math.min(yMin, canonLoss);
      yMax = Math.max(yMax, canonLoss);
    }
    if (hasEvalRef && evalLoss >= yMin * 0.65 && evalLoss <= yMax * 1.35) {
      yMin = Math.min(yMin, evalLoss);
      yMax = Math.max(yMax, evalLoss);
    }
    const pad = Math.max(0.08, (yMax - yMin) * 0.12);
    const lo = Math.max(0, yMin - pad);
    const hi = yMax + pad;

    let W = 0, focusIdx = -1;
    let cross = null, here = null;

    const X = i => L + (pts.length > 1 ? (i / (pts.length - 1)) : 0) * (W - L - R);
    const Y = v => T + (1 - (v - lo) / Math.max(1e-6, hi - lo)) * (H - T - B);

    const showPoint = (idx, clientX, clientY) => {
      if (idx < 0 || idx >= pts.length || !cross || !here) return;
      focusIdx = idx;
      const p = pts[idx];
      const cx = X(idx), cy = Y(p.y);
      cross.setAttribute('x1', cx); cross.setAttribute('x2', cx);
      cross.setAttribute('y1', T); cross.setAttribute('y2', H - B);
      cross.style.display = '';
      here.setAttribute('cx', cx); here.setAttribute('cy', cy);
      here.style.display = '';
      const rows = [msg('tipLoss', { v: p.y.toFixed(3), w: fmtWords(p.y) })];
      if (p.step !== null) rows.push(msg('tipStep', { s: num(p.step) }));
      const box = wrap.getBoundingClientRect();
      const scaleX = box.width ? (box.width / Math.max(1, W)) : 1;
      const scaleY = box.height ? (box.height / H) : 1;
      const tx = clientX != null ? clientX : (box.left + cx * scaleX);
      const ty = clientY != null ? clientY : (box.top + cy * scaleY);
      showTip(tx, ty, p.label, ...rows);
    };

    const clearPoint = () => {
      focusIdx = -1;
      if (cross) cross.style.display = 'none';
      if (here) here.style.display = 'none';
      hideTip();
    };

    const render = () => {
      W = Math.max(260, Math.round(wrap.getBoundingClientRect().width || 640));
      const root = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': msg('chartCandidate') });
      for (let g = 0; g <= 4; g++) {
        const v = lo + (hi - lo) * (g / 4);
        const y = Y(v);
        root.append(svg('line', { class: 'grid', x1: L, x2: W - R, y1: y, y2: y }));
        root.append(svg('text', { x: L - 6, y: y + 4, 'text-anchor': 'end' }, v.toFixed(2)));
      }
      if (hasCanonRef && canonLoss >= lo && canonLoss <= hi) {
        const cy = Y(canonLoss);
        root.append(svg('line', { class: 'ref-canon', x1: L, x2: W - R, y1: cy, y2: cy }));
      }
      if (hasEvalRef && evalLoss >= lo && evalLoss <= hi) {
        const ey = Y(evalLoss);
        root.append(svg('line', { class: 'ref-eval', x1: L, x2: W - R, y1: ey, y2: ey }));
      }
      const dPath = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${X(i).toFixed(1)},${Y(p.y).toFixed(1)}`).join(' ');
      root.append(svg('path', { class: 'line', d: dPath }));
      const last = pts[pts.length - 1];
      const lx = X(pts.length - 1), ly = Y(last.y);
      root.append(svg('circle', { class: 'dot', cx: lx, cy: ly, r: 4 }));
      root.append(svg('text', { class: 'last', x: lx + 8, y: ly + 5 }, last.y.toFixed(2)));

      cross = svg('line', { class: 'cross', x1: 0, x2: 0, y1: T, y2: H - B, style: 'display:none' });
      here = svg('circle', { class: 'dot', cx: 0, cy: 0, r: 5, style: 'display:none' });
      root.append(cross, here);
      wrap.replaceChildren(root);
    };

    const onMove = ev => {
      const box = wrap.getBoundingClientRect();
      if (!box.width) return;
      const svgX = (ev.clientX - box.left) * (W / box.width);
      const rel = (svgX - L) / Math.max(1, W - L - R);
      const idx = Math.max(0, Math.min(pts.length - 1, Math.round(rel * (pts.length - 1))));
      showPoint(idx, ev.clientX, ev.clientY);
    };
    const onKey = ev => {
      if (ev.key !== 'ArrowLeft' && ev.key !== 'ArrowRight') return;
      ev.preventDefault();
      const next = focusIdx < 0
        ? (ev.key === 'ArrowLeft' ? pts.length - 1 : 0)
        : Math.max(0, Math.min(pts.length - 1, focusIdx + (ev.key === 'ArrowRight' ? 1 : -1)));
      showPoint(next);
    };

    wrap.addEventListener('pointerdown', onMove);
    wrap.addEventListener('pointermove', onMove);
    wrap.addEventListener('pointerleave', clearPoint);
    wrap.addEventListener('blur', clearPoint);
    wrap.addEventListener('keydown', onKey);
    let ro = null;
    if (typeof ResizeObserver === 'function') {
      ro = new ResizeObserver(render);
      ro.observe(wrap);
    }
    render();
    activeChartCleanup = () => {
      clearPoint();
      if (ro) ro.disconnect();
      wrap.removeEventListener('pointerdown', onMove);
      wrap.removeEventListener('pointermove', onMove);
      wrap.removeEventListener('pointerleave', clearPoint);
      wrap.removeEventListener('blur', clearPoint);
      wrap.removeEventListener('keydown', onKey);
    };
  };

  const renderSection = (data, { focusTab = false } = {}) => {
    const tracks = visibleTracksOf(data);
    if (!data || tracks.length === 0) {
      clearSection();
      return;
    }

    if (!selectedTrackId || !tracks.some(t => t.trackId === selectedTrackId)) {
      selectedTrackId = tracks[0].trackId;
    }
    const activeIdx = Math.max(0, tracks.findIndex(t => t.trackId === selectedTrackId));
    const track = tracks[activeIdx];
    const canonical = data.canonical || {};
    const canonVer = canonical.modelVersion ? `Crowd-${canonical.modelVersion}` : 'CrowdGPT';

    const frag = document.createDocumentFragment();
    frag.append(el('h2', {}, msg('heading')));
    frag.append(el('p', { className: 'can-lead' },
      data.enabled ? msg('lead', { canonical: canonVer }) : msg('pausedLead')));

    // Traffic split bar (canonical vs candidate tracks).
    const traffic = data.traffic || {};
    const shares = (traffic && typeof traffic.shares === 'object' && traffic.shares) || {};
    const activeTracks = tracks.filter(t => t.status === 'active');
    const winSize = optPos(traffic.windowSize);
    const useObserved = winSize !== null && Object.keys(shares).length > 0;
    const showTargetSplit = !useObserved && !!data.enabled && activeTracks.length > 0;
    if (useObserved || showTargetSplit) {
      const splitWrap = el('div', { className: 'can-split' });
      const bar = el('div', { className: 'can-split-bar' });
      const key = el('ul', { className: 'can-split-key' });

      const splitTracks = useObserved
        ? tracks.filter(t => t.status === 'active' || (hasOwn(shares, t.trackId) && clamp01(shares[t.trackId]) > 0))
        : activeTracks;

      let candTotal = 0;
      const candRows = splitTracks.map((t, idx) => {
        const obs = useObserved ? (hasOwn(shares, t.trackId) ? clamp01(shares[t.trackId]) : 0) : null;
        const target = clamp01(t.trafficShare);
        const widthFrac = obs !== null ? obs : target;
        candTotal += widthFrac;
        return { track: t, widthFrac, obs, target, cls: idx % 2 === 0 ? 'cand' : 'cand-alt' };
      });
      const canonFrac = useObserved
        ? (hasOwn(shares, 'canonical') ? clamp01(shares.canonical) : 0)
        : Math.max(0, 1 - candTotal);

      const canonSeg = el('span', { className: 'can-split-seg canon' });
      canonSeg.style.width = `${(canonFrac * 100).toFixed(2)}%`;
      bar.append(canonSeg);
      key.append(el('li', {}, el('span', { className: 'can-swatch canon' }),
        `${msg('canonical', { ver: canonical.modelVersion || 'live' })}: ${fmtPct(canonFrac)}%`));

      candRows.forEach(row => {
        const seg = el('span', { className: `can-split-seg ${row.cls}` });
        seg.style.width = `${(row.widthFrac * 100).toFixed(2)}%`;
        bar.append(seg);
        const name = row.track.label || row.track.trackId;
        const extra = row.obs !== null
          ? `${fmtPct(row.obs)}% (${msg('trafficTarget', { pct: fmtPct(row.target) })})`
          : `${fmtPct(row.target)}%`;
        key.append(el('li', {}, el('span', { className: `can-swatch ${row.cls}` }), `${name}: ${extra}`));
      });

      splitWrap.append(bar, key);
      if (useObserved) {
        splitWrap.append(el('p', { className: 'live' }, msg('trafficWindow', { n: num(winSize) })));
      }
      frag.append(splitWrap);
    }

    // Tabs when multiple candidate tracks are visible.
    let activeTabBtn = null;
    if (tracks.length > 1) {
      const tablist = setAttrs(el('div', { className: 'can-tabs' }), {
        role: 'tablist',
        'aria-label': msg('heading'),
      });
      const selectByIndex = (idx, moveFocus) => {
        const next = tracks[(idx + tracks.length) % tracks.length];
        if (!next || selectedTrackId === next.trackId) return;
        selectedTrackId = next.trackId;
        renderSection(lastStatus, { focusTab: moveFocus });
        ensureHistory(next.trackId);
      };
      tracks.forEach((t, idx) => {
        const active = idx === activeIdx;
        const btn = setAttrs(el('button', {
          type: 'button',
          id: `can-tab-${idx}`,
          tabIndex: active ? 0 : -1,
          onclick: () => selectByIndex(idx, true),
        }, t.label || t.trackId), {
          role: 'tab',
          'aria-selected': active ? 'true' : 'false',
          'aria-controls': 'can-panel',
        });
        btn.addEventListener('keydown', ev => {
          if (ev.key === 'ArrowRight') { ev.preventDefault(); selectByIndex(idx + 1, true); }
          else if (ev.key === 'ArrowLeft') { ev.preventDefault(); selectByIndex(idx - 1, true); }
          else if (ev.key === 'Home') { ev.preventDefault(); selectByIndex(0, true); }
          else if (ev.key === 'End') { ev.preventDefault(); selectByIndex(tracks.length - 1, true); }
        });
        if (active) activeTabBtn = btn;
        tablist.append(btn);
      });
      frag.append(tablist);
    }

    // Active candidate card.
    const card = el('div', { className: 'can-card', id: 'can-panel' });
    if (tracks.length > 1) {
      setAttrs(card, { role: 'tabpanel', 'aria-labelledby': `can-tab-${activeIdx}` });
    }
    const head = el('div', { className: 'can-head' });
    const titleRow = el('div', { className: 'can-title-row' });
    titleRow.append(el('h3', {}, track.label || track.trackId));
    const stRaw = String(track.status || 'active');
    const stKey = `st_${stRaw}`;
    const stLabel = hasOwn(dict, stKey) || hasOwn(COPY.en, stKey) ? msg(stKey) : stRaw;
    titleRow.append(el('span', { className: `can-pill ${stRaw.replace(/[^a-z]/g, '')}` }, stLabel));
    if (track.modelVersion) {
      titleRow.append(el('span', { className: 'can-pill' }, String(track.modelVersion)));
    }
    head.append(titleRow);

    const meta = el('div', { className: 'can-meta' });
    meta.append(el('code', {}, track.trackId));
    if (track.architecture) meta.append(el('span', {}, String(track.architecture)));
    if (typeof track.hfRepoId === 'string' && SAFE_HF_REPO.test(track.hfRepoId)) {
      meta.append(el('a', {
        href: `https://huggingface.co/${track.hfRepoId}`,
        target: '_blank',
        rel: 'noopener',
      }, msg('hfLink')));
    }
    head.append(meta);
    card.append(head);

    // Metrics grid.
    const curLoss = optPos(track.avgLoss) ?? optPos(track.lastLoss);
    const hasLoss = curLoss !== null;
    const he = track.heldoutEval && typeof track.heldoutEval === 'object' ? track.heldoutEval : null;
    const heLoss = he ? optPos(he.loss) : null;
    let heSub = msg('heldoutPending');
    if (heLoss !== null) {
      const loCi = optNum(he.ciLow), hiCi = optNum(he.ciHigh);
      heSub = (loCi !== null && hiCi !== null)
        ? `CI ${loCi.toFixed(3)}–${hiCi.toFixed(3)}`
        : msg('avgLossSub', { n: fmtWords(heLoss) });
    }
    const obsShare = useObserved
      ? (hasOwn(shares, track.trackId) ? clamp01(shares[track.trackId]) : 0)
      : null;

    const dl = el('dl', { className: 'can-nums' });
    const addMetric = (label, value, sub) => {
      const dd = el('dd', {}, value);
      if (sub) dd.append(el('small', {}, sub));
      dl.append(el('div', {}, el('dt', {}, label), dd));
    };
    addMetric(msg('avgLoss'), hasLoss ? curLoss.toFixed(3) : '–',
      hasLoss ? msg('avgLossSub', { n: fmtWords(curLoss) }) : '');
    addMetric(msg('heldout'), heLoss !== null ? heLoss.toFixed(3) : '–', heSub);
    addMetric(msg('changes'), num(optNum(track.globalStep) ?? 0),
      msg('submissionsSub', { ok: num(optNum(track.acceptedSubmissions) ?? 0) }));
    addMetric(msg('tokens'), fmtTokens(track.totalTokens), '');
    addMetric(msg('share'), `${fmtPct(track.trafficShare)}%`,
      obsShare !== null ? msg('observedShare', { pct: fmtPct(obsShare) }) : '');
    addMetric(msg('clients'), num(optNum(track.activeLeases) ?? 0),
      msg('clientsSub', { leases: num(optNum(track.activeLeases) ?? 0), tasks: num(optNum(track.activeTasks) ?? 0) }));
    card.append(dl);

    const chartHost = el('div', { className: 'can-chart-host' });
    card.append(chartHost);
    frag.append(card);

    const promos = Array.isArray(data.promotionHistory) ? data.promotionHistory : [];
    if (promos.length > 0) {
      const latest = promos[promos.length - 1];
      if (latest && latest.trackId) {
        frag.append(el('p', { className: 'can-promo' }, msg('promotedNote', {
          track: String(latest.trackId),
          ver: String(latest.modelVersion || ''),
          tokens: fmtTokens(latest.totalTokens),
        })));
      }
    }

    host.hidden = false;
    host.replaceChildren(frag);
    activeChartHost = chartHost;
    mountChart(chartHost, track, canonical, historyCache.get(track.trackId) || null);
    if (focusTab && activeTabBtn && typeof activeTabBtn.focus === 'function') {
      activeTabBtn.focus();
    }
  };

  const ensureHistory = async trackId => {
    if (!trackId) return;
    const reqId = ++historyReqSeq;
    const res = await fetchJson(`/api/canary/tracks/${encodeURIComponent(trackId)}/loss_history?rounds=2000&pools=2000`);
    if (reqId !== historyReqSeq) return;
    if (res.ok && res.data && typeof res.data === 'object') {
      historyCache.set(trackId, res.data);
      if (lastStatus && selectedTrackId === trackId && activeChartHost) {
        const tracks = visibleTracksOf(lastStatus);
        const track = tracks.find(t => t.trackId === trackId);
        if (track) mountChart(activeChartHost, track, lastStatus.canonical || {}, res.data);
      }
    }
  };

  const refreshCanary = async () => {
    const res = await fetchJson('/api/canary/status');
    if (!res.ok) {
      // Older server (404/405/501) or initial failure -> stay cleanly hidden.
      // Transient 5xx/network hiccup after already rendering -> preserve snapshot.
      if (!lastStatus || res.status === 404 || res.status === 405 || res.status === 501) {
        clearSection();
      }
      return;
    }
    const data = res.data;
    if (!data || typeof data !== 'object' || !Array.isArray(data.tracks)) {
      clearSection();
      return;
    }
    lastStatus = data;
    renderSection(data);
    const tracks = visibleTracksOf(data);
    if (tracks.length > 0) {
      const activeId = (selectedTrackId && tracks.some(t => t.trackId === selectedTrackId))
        ? selectedTrackId
        : tracks[0].trackId;
      await ensureHistory(activeId);
    }
  };

  refreshCanary();
  setInterval(() => { if (!document.hidden) refreshCanary(); }, 300000);
})();
