/* Chat with Crowd-v1.7 in the browser: WebGPU when available, WebAssembly otherwise. */
{
const SITE_ROOT = document.documentElement.dataset.root || './'
const CHAT_ROOT = SITE_ROOT + 'static/chat/'
const HF_BASE = window.CROWDGPT_CHAT_WEIGHT_BASE || 'https://huggingface.co/CrowdGPT/Crowd-v1.7/resolve/main/'
const URLS = {
  model: HF_BASE + 'model_bf16.safetensors',
  engram: HF_BASE + 'engram_bf16.safetensors',
  tokenizer: HF_BASE + 'tokenizer.json',
}
const HF_API_URL = window.CROWDGPT_CHAT_CHECKPOINT_API || 'https://huggingface.co/api/models/CrowdGPT/Crowd-v1.7?blobs=true'
const CHECKPOINT_STORAGE_KEY = 'crowdgpt_chat_checkpoint_v1'
const WEIGHT_CACHE_NAME = 'crowdgpt-weights-v1'
const MODEL_BYTES = 1322098466
const ENGRAM_BYTES = 699999232
const TOKENIZER_BYTES = 4764935
const MAX_CONTEXT = 1024
const MAX_NEW_TOKENS = 96
const STOP_IDS = new Set([65473, 65476]) // <|endoftext|>, <|im_end|>

const LANG = (document.documentElement.lang || 'en').slice(0, 2)
const STRINGS = {
  en: {
    you: 'You', checking: 'Checking device…', webgpu: 'WebGPU', wasm: 'WebAssembly fallback',
    webgpu_failed: 'WebGPU failed, switching to WebAssembly…', loading: 'Loading the model…',
    tokenizer: 'Loading tokenizer…', preparing: 'Preparing the model…',
    cached: 'Loading cached weights…', downloading: 'Downloading {label}… {pct}%',
    newer_available: 'A newer checkpoint is available, want to download it?',
    download_new: 'Download', use_cached: 'Use cached',
    model_label: 'model weights', engram_label: 'Engram weights',
    webgpu_load: 'Loading model into WebGPU…', wasm_load: 'Loading model into WebAssembly…',
    wasm_memory: 'Preparing WebAssembly memory…', generating: 'Generating… {n} tokens',
    context: 'Reading conversation… {n}/{total}', context_prompt: 'Reading prompt… {n}/{total}',
    stopped: 'Stopped.', retrying: 'Retrying {label}…',
    load_error: 'Could not load the model: {message}',
    wasm_alloc: 'Could not allocate 2 GB for the WebAssembly fallback. Try a desktop browser with more memory, or use the app.',
    empty_reply: '(The model returned an empty reply.)',
    thinking: 'Thinking…', reasoning: 'Reasoning',
    stopped_reply: '(Stopped.)', send: 'Send', stop: 'Stop', clear: 'Clear chat',
    placeholder: 'Write a message…',
    note_webgpu: 'WebGPU is available. The model runs locally on your GPU.',
    note_wasm: 'WebGPU is not available here, so the model runs in the WebAssembly fallback on your CPU. It is slower, but still local.',
    first_load: 'The first message downloads about 2 GB of weights. Your browser keeps them cached for next time.',
    bars: 'Each bar is a piece of the answer. Tall ones are where the model hesitated.',
    pick_other: 'Pick another one and the answer continues from there.',
    no_other: 'Nothing else came close.',
    copy: 'Copy',
    copied: 'Copied',
    again: 'Try again',
    path: 'Path {n} of {total}',
    path_prev: 'Previous path',
    path_next: 'Next path',
    considered: 'What else the model considered',
    wave: 'Send a wave',
  },
  fr: {
    you: 'Vous', checking: 'Vérification de l’appareil…', webgpu: 'WebGPU', wasm: 'WebAssembly (secours)',
    webgpu_failed: 'WebGPU a échoué, passage à WebAssembly…', loading: 'Chargement du modèle…',
    tokenizer: 'Chargement du tokenizer…', preparing: 'Préparation du modèle…',
    cached: 'Chargement des poids en cache…', downloading: 'Téléchargement de {label}… {pct}%',
    newer_available: 'Un checkpoint plus récent est disponible, voulez-vous le télécharger ?',
    download_new: 'Télécharger', use_cached: 'Utiliser le cache',
    model_label: 'poids du modèle', engram_label: 'poids Engram',
    webgpu_load: 'Chargement du modèle dans WebGPU…', wasm_load: 'Chargement du modèle dans WebAssembly…',
    wasm_memory: 'Préparation de la mémoire WebAssembly…', generating: 'Génération… {n} tokens',
    context: 'Lecture de la conversation… {n}/{total}', context_prompt: 'Lecture du prompt… {n}/{total}',
    stopped: 'Arrêté.', retrying: 'Nouvel essai de {label}…',
    load_error: 'Impossible de charger le modèle : {message}',
    wasm_alloc: 'Impossible d’allouer 2 Go pour le secours WebAssembly. Essayez un navigateur de bureau avec plus de mémoire, ou utilisez l’application.',
    empty_reply: '(Le modèle n’a renvoyé aucune réponse.)',
    thinking: 'Réflexion…', reasoning: 'Raisonnement',
    stopped_reply: '(Arrêté.)', send: 'Envoyer', stop: 'Stop', clear: 'Effacer la discussion',
    placeholder: 'Écrire un message…',
    note_webgpu: 'WebGPU est disponible. Le modèle tourne localement sur votre GPU.',
    note_wasm: 'WebGPU n’est pas disponible ici, le modèle tourne donc dans le secours WebAssembly sur votre processeur. C’est plus lent, mais toujours local.',
    first_load: 'Le premier message télécharge environ 2 Go de poids. Votre navigateur les garde en cache pour la prochaine fois.',
    bars: 'Chaque barre est un morceau de la réponse. Les plus hautes montrent où le modèle a hésité.',
    pick_other: 'Choisissez-en un autre et la réponse reprend à partir de là.',
    no_other: 'Rien d’autre ne s’en approchait.',
    copy: 'Copier',
    copied: 'Copié',
    again: 'Réessayer',
    path: 'Version {n} sur {total}',
    path_prev: 'Version précédente',
    path_next: 'Version suivante',
    considered: 'Ce que le modèle a aussi envisagé',
    wave: 'Envoyer une onde',
  },
  es: {
    you: 'Tú', checking: 'Comprobando el dispositivo…', webgpu: 'WebGPU', wasm: 'WebAssembly (respaldo)',
    webgpu_failed: 'WebGPU falló, cambiando a WebAssembly…', loading: 'Cargando el modelo…',
    tokenizer: 'Cargando el tokenizador…', preparing: 'Preparando el modelo…',
    cached: 'Cargando pesos guardados…', downloading: 'Descargando {label}… {pct}%',
    newer_available: 'Hay un checkpoint más reciente disponible, ¿quieres descargarlo?',
    download_new: 'Descargar', use_cached: 'Usar caché',
    model_label: 'pesos del modelo', engram_label: 'pesos Engram',
    webgpu_load: 'Cargando el modelo en WebGPU…', wasm_load: 'Cargando el modelo en WebAssembly…',
    wasm_memory: 'Preparando la memoria WebAssembly…', generating: 'Generando… {n} tokens',
    context: 'Leyendo la conversación… {n}/{total}', context_prompt: 'Leyendo el prompt… {n}/{total}',
    stopped: 'Detenido.', retrying: 'Reintentando {label}…',
    load_error: 'No se pudo cargar el modelo: {message}',
    wasm_alloc: 'No se pudieron asignar 2 GB para el respaldo WebAssembly. Prueba un navegador de escritorio con más memoria o usa la aplicación.',
    empty_reply: '(El modelo no devolvió ninguna respuesta.)',
    thinking: 'Pensando…', reasoning: 'Razonamiento',
    stopped_reply: '(Detenido.)', send: 'Enviar', stop: 'Parar', clear: 'Borrar chat',
    placeholder: 'Escribe un mensaje…',
    note_webgpu: 'WebGPU está disponible. El modelo se ejecuta localmente en tu GPU.',
    note_wasm: 'WebGPU no está disponible aquí, así que el modelo se ejecuta en el respaldo WebAssembly sobre tu CPU. Es más lento, pero sigue siendo local.',
    first_load: 'El primer mensaje descarga unos 2 GB de pesos. El navegador los guarda en caché para la próxima vez.',
    bars: 'Cada barra es un trozo de la respuesta. Las altas son donde el modelo dudó.',
    pick_other: 'Elige otro y la respuesta sigue desde ahí.',
    no_other: 'Nada más se acercaba.',
    copy: 'Copiar',
    copied: 'Copiado',
    again: 'Probar otra vez',
    path: 'Camino {n} de {total}',
    path_prev: 'Camino anterior',
    path_next: 'Camino siguiente',
    considered: 'Qué más consideró el modelo',
    wave: 'Enviar una onda',
  },
  de: {
    you: 'Du', checking: 'Gerät wird geprüft…', webgpu: 'WebGPU', wasm: 'WebAssembly-Ersatz',
    webgpu_failed: 'WebGPU ist fehlgeschlagen, wechsle zu WebAssembly…', loading: 'Modell wird geladen…',
    tokenizer: 'Tokenizer wird geladen…', preparing: 'Modell wird vorbereitet…',
    cached: 'Gespeicherte Gewichte werden geladen…', downloading: '{label} werden geladen… {pct}%',
    newer_available: 'Ein neuerer Checkpoint ist verfügbar, möchtest du ihn herunterladen?',
    download_new: 'Herunterladen', use_cached: 'Cache verwenden',
    model_label: 'Modellgewichte', engram_label: 'Engram-Gewichte',
    webgpu_load: 'Modell wird in WebGPU geladen…', wasm_load: 'Modell wird in WebAssembly geladen…',
    wasm_memory: 'WebAssembly-Speicher wird vorbereitet…', generating: 'Erzeuge… {n} Tokens',
    context: 'Gespräch wird gelesen… {n}/{total}', context_prompt: 'Prompt wird gelesen… {n}/{total}',
    stopped: 'Gestoppt.', retrying: '{label} wird erneut versucht…',
    load_error: 'Das Modell konnte nicht geladen werden: {message}',
    wasm_alloc: 'Für den WebAssembly-Ersatz konnten keine 2 GB Speicher reserviert werden. Versuche einen Desktop-Browser mit mehr Speicher oder nutze die App.',
    empty_reply: '(Das Modell hat keine Antwort geliefert.)',
    thinking: 'Denkt nach…', reasoning: 'Überlegung',
    stopped_reply: '(Gestoppt.)', send: 'Senden', stop: 'Stopp', clear: 'Chat löschen',
    placeholder: 'Nachricht schreiben…',
    note_webgpu: 'WebGPU ist verfügbar. Das Modell läuft lokal auf deiner GPU.',
    note_wasm: 'WebGPU ist hier nicht verfügbar, daher läuft das Modell im WebAssembly-Ersatz auf deiner CPU. Es ist langsamer, aber weiterhin lokal.',
    first_load: 'Die erste Nachricht lädt etwa 2 GB Gewichte herunter. Der Browser hält sie für das nächste Mal im Cache.',
    bars: 'Jeder Balken ist ein Stück der Antwort. Bei den hohen hat das Modell gezögert.',
    pick_other: 'Wähle ein anderes, und die Antwort geht von dort aus weiter.',
    no_other: 'Nichts anderes kam infrage.',
    copy: 'Kopieren',
    copied: 'Kopiert',
    again: 'Noch einmal',
    path: 'Variante {n} von {total}',
    path_prev: 'Vorherige Variante',
    path_next: 'Nächste Variante',
    considered: 'Was das Modell noch erwogen hat',
    wave: 'Eine Welle senden',
  },
  pt: {
    you: 'Tu', checking: 'A verificar o dispositivo…', webgpu: 'WebGPU', wasm: 'WebAssembly (alternativa)',
    webgpu_failed: 'O WebGPU falhou, a mudar para WebAssembly…', loading: 'A carregar o modelo…',
    tokenizer: 'A carregar o tokenizer…', preparing: 'A preparar o modelo…',
    cached: 'A carregar pesos guardados…', downloading: 'A transferir {label}… {pct}%',
    newer_available: 'Há um checkpoint mais recente disponível, queres transferi-lo?',
    download_new: 'Transferir', use_cached: 'Usar cache',
    model_label: 'pesos do modelo', engram_label: 'pesos Engram',
    webgpu_load: 'A carregar o modelo no WebGPU…', wasm_load: 'A carregar o modelo no WebAssembly…',
    wasm_memory: 'A preparar a memória WebAssembly…', generating: 'A gerar… {n} tokens',
    context: 'A ler a conversa… {n}/{total}', context_prompt: 'A ler o prompt… {n}/{total}',
    stopped: 'Parado.', retrying: 'A tentar {label} novamente…',
    load_error: 'Não foi possível carregar o modelo: {message}',
    wasm_alloc: 'Não foi possível alocar 2 GB para a alternativa WebAssembly. Tenta um navegador de computador com mais memória ou usa a aplicação.',
    empty_reply: '(O modelo não devolveu resposta.)',
    thinking: 'A pensar…', reasoning: 'Raciocínio',
    stopped_reply: '(Parado.)', send: 'Enviar', stop: 'Parar', clear: 'Limpar conversa',
    placeholder: 'Escreve uma mensagem…',
    note_webgpu: 'O WebGPU está disponível. O modelo corre localmente na tua GPU.',
    note_wasm: 'O WebGPU não está disponível aqui, por isso o modelo corre na alternativa WebAssembly no teu processador. É mais lento, mas continua a ser local.',
    first_load: 'A primeira mensagem transfere cerca de 2 GB de pesos. O navegador guarda-os em cache para a próxima vez.',
    bars: 'Cada barra é um pedaço da resposta. As altas são onde o modelo hesitou.',
    pick_other: 'Escolhe outro e a resposta continua a partir daí.',
    no_other: 'Mais nada andou perto.',
    copy: 'Copiar',
    copied: 'Copiado',
    again: 'Tentar outra vez',
    path: 'Caminho {n} de {total}',
    path_prev: 'Caminho anterior',
    path_next: 'Caminho seguinte',
    considered: 'O que mais o modelo considerou',
    wave: 'Enviar uma onda',
  },
  zh: {
    you: '你', checking: '正在检查设备…', webgpu: 'WebGPU', wasm: 'WebAssembly 后备',
    webgpu_failed: 'WebGPU 失败，切换到 WebAssembly…', loading: '正在加载模型…',
    tokenizer: '正在加载分词器…', preparing: '正在准备模型…',
    cached: '正在读取缓存的权重…', downloading: '正在下载{label}… {pct}%',
    newer_available: '有更新的 checkpoint 可用，要下载吗？',
    download_new: '下载', use_cached: '使用缓存',
    model_label: '模型权重', engram_label: 'Engram 权重',
    webgpu_load: '正在将模型加载到 WebGPU…', wasm_load: '正在将模型加载到 WebAssembly…',
    wasm_memory: '正在准备 WebAssembly 内存…', generating: '正在生成… {n} 个 token',
    context: '正在读取对话… {n}/{total}', context_prompt: '正在读取提示词… {n}/{total}',
    stopped: '已停止。', retrying: '正在重试{label}…',
    load_error: '无法加载模型：{message}',
    wasm_alloc: '无法为 WebAssembly 后备分配 2 GB 内存。请尝试内存更大的桌面浏览器，或使用应用。',
    empty_reply: '（模型没有返回内容。）',
    thinking: '思考中…', reasoning: '推理',
    stopped_reply: '（已停止。）', send: '发送', stop: '停止', clear: '清空对话',
    placeholder: '输入消息…',
    note_webgpu: 'WebGPU 可用。模型在你的 GPU 上本地运行。',
    note_wasm: '这里没有 WebGPU，因此模型在 CPU 上通过 WebAssembly 后备运行。速度较慢，但仍完全在本地。',
    first_load: '第一条消息会下载约 2 GB 的权重。浏览器会缓存它们，下次无需重新下载。',
    bars: '每一条代表回答中的一小段。越高，说明模型在那里越犹豫。',
    pick_other: '选择另一个，回答就会从那里继续。',
    no_other: '没有其他接近的选项。',
    copy: '复制',
    copied: '已复制',
    again: '再试一次',
    path: '第 {n} 条，共 {total} 条',
    path_prev: '上一条',
    path_next: '下一条',
    considered: '模型还考虑过的选项',
    wave: '发出一道波',
  },
  ja: {
    you: 'あなた', checking: 'デバイスを確認中…', webgpu: 'WebGPU', wasm: 'WebAssembly フォールバック',
    webgpu_failed: 'WebGPU に失敗したため WebAssembly に切り替えています…', loading: 'モデルを読み込み中…',
    tokenizer: 'トークナイザーを読み込み中…', preparing: 'モデルを準備中…',
    cached: 'キャッシュ済みの重みを読み込み中…', downloading: '{label}をダウンロード中… {pct}%',
    newer_available: '新しいチェックポイントが利用可能です。ダウンロードしますか？',
    download_new: 'ダウンロード', use_cached: 'キャッシュを使う',
    model_label: 'モデルの重み', engram_label: 'Engram の重み',
    webgpu_load: 'モデルを WebGPU に読み込み中…', wasm_load: 'モデルを WebAssembly に読み込み中…',
    wasm_memory: 'WebAssembly のメモリを準備中…', generating: '生成中… {n} トークン',
    context: '会話を読み込み中… {n}/{total}', context_prompt: 'プロンプトを読み込み中… {n}/{total}',
    stopped: '停止しました。', retrying: '{label}を再試行中…',
    load_error: 'モデルを読み込めませんでした：{message}',
    wasm_alloc: 'WebAssembly フォールバック用の 2 GB を確保できませんでした。メモリの多いデスクトップブラウザを使うか、アプリを使ってください。',
    empty_reply: '（モデルは何も返しませんでした。）',
    thinking: '考え中…', reasoning: '推論',
    stopped_reply: '（停止しました。）', send: '送信', stop: '停止', clear: '会話を消去',
    placeholder: 'メッセージを入力…',
    note_webgpu: 'WebGPU が利用できます。モデルはあなたの GPU 上でローカルに動きます。',
    note_wasm: 'ここでは WebGPU が使えないため、CPU 上の WebAssembly フォールバックでモデルを動かします。遅くなりますが、ローカルで実行されます。',
    first_load: '最初のメッセージで約 2 GB の重みをダウンロードします。ブラウザがキャッシュするので次回は不要です。',
    bars: '1 本の棒が回答のひとかけらです。高いところはモデルが迷った部分です。',
    pick_other: '別の候補を選ぶと、そこから回答が続きます。',
    no_other: 'ほかに近い候補はありませんでした。',
    copy: 'コピー',
    copied: 'コピーしました',
    again: 'もう一度',
    path: '{total} 通り中 {n} 番目',
    path_prev: '前の回答',
    path_next: '次の回答',
    considered: 'モデルが考えたほかの候補',
    wave: '波を送る',
  },
}
const tr = (key, vars = {}) => {
  const s = (STRINGS[LANG] && STRINGS[LANG][key]) || STRINGS.en[key] || key
  return s.replace(/\{(\w+)\}/g, (_, k) => vars[k] !== undefined ? vars[k] : `{${k}}`)
}

const $ = (s) => document.querySelector(s)
const logEl = $('#chat-log')
const formEl = $('#chat-form')
const inputEl = $('#chat-input')
const sendEl = $('#chat-send')
const stopEl = $('#chat-stop')
const maxTokensEl = $('#chat-max-tokens')
const temperatureEl = $('#chat-temperature')
const thinkingEl = $('#chat-thinking')
const templateEl = $('#chat-template')
const clearEl = $('#chat-clear')
const statusEl = $('#chat-status')
const statusTextEl = $('#chat-status-text')
const progressEl = $('#chat-progress')
const fillEl = $('#chat-progress-fill')
const chipEl = $('#chat-chip')
const chipTextEl = $('#chat-chip-text')
const noteEl = $('#chat-note')
const emptyEl = $('#chat-empty')
const seatEl = $('#chat-seat')
const temperatureOutEl = $('#chat-temperature-value')
const popEl = $('#chat-pop')
const cardEl = $('.chat-card')

const state = {
  detected: null,
  backend: null,
  model: null,
  tokenizer: null,
  loading: null,
  messages: [],
  busy: false,
  stopRequested: false,
  abort: null,
  loadingAbort: null,
  progressStage: 'idle',
  turn: null,
}

const waves = window.CrowdGPTWaves?.create({
  stage: cardEl, canvas: $('#chat-waves'), hero: seatEl, dock: $('#chat-dock'),
  quiet: () => {
    if (!cardEl.classList.contains('docked')) return (cardEl.classList.contains('is-loading') ? statusEl : $('#chat-words')).getBoundingClientRect()
    const box = logEl.getBoundingClientRect(), end = logEl.lastElementChild.getBoundingClientRect()
    const side = Math.max(0, (box.width - 760) / 2)
    return { left: box.left + side, right: box.right - side, top: box.top, bottom: Math.min(box.bottom, end.bottom) }
  },
  temperature: () => chosenTemperature(),
}) || { set() {}, rest() {}, calm() {}, off() {}, pulse() {}, burst() {}, tick() {}, kick() {} }
function dock(on) { cardEl.classList.toggle('docked', on); waves.set({ docked: on }) }

function setChip(kind) {
  if (!chipEl) return
  chipEl.dataset.b = kind
  const label = kind === 'webgpu' ? tr('webgpu') : kind === 'wasm' ? tr('wasm') : tr('checking')
  if (chipTextEl) chipTextEl.textContent = label
  else chipEl.textContent = label
}

function setStatus(text, pct) {
  if (!statusEl) return
  statusEl.hidden = !text
  statusTextEl.textContent = text || ''
  if (pct == null) {
    progressEl.hidden = true
  } else {
    progressEl.hidden = false
    const part = Math.max(0, Math.min(100, Number(pct) || 0))
    fillEl.style.width = part + '%'
    if (state.loading) waves.set({ fill: Math.min(.985, part / 100) })
  }
}
function setNote(text) { if (noteEl) noteEl.textContent = text }

/* The chat fills what is left of the window under the site's header. */
function fitChatCard() {
  if (!cardEl) return
  const top = cardEl.getBoundingClientRect().top + window.scrollY
  cardEl.style.height = Math.max(460, window.innerHeight - top) + 'px'
  waves.kick()
}

function updateComposer() {
  const hasText = inputEl.value.trim().length > 0
  sendEl.disabled = state.busy || !hasText
  sendEl.hidden = state.busy
  stopEl.hidden = !state.busy
  logEl.setAttribute('aria-busy', state.busy)
  inputEl.disabled = state.busy
  clearEl.disabled = state.busy || !state.messages.length
}

function hideEmpty() { if (emptyEl) emptyEl.hidden = true }
function showEmpty() { if (emptyEl) emptyEl.hidden = false }

function appendMessage(role, text = '', pending = false) {
  hideEmpty()
  const article = document.createElement('article')
  article.className = 'chat-msg ' + role
  const who = document.createElement('div')
  who.className = 'chat-role'
  who.textContent = role === 'user' ? tr('you') : 'CrowdGPT'
  const body = document.createElement('div')
  body.className = 'chat-text' + (pending ? ' pending' : '')
  body.textContent = text
  article.append(who, body)
  logEl.append(article)
  logEl.scrollTop = logEl.scrollHeight
  return body
}

function scrollLog(force = false) {
  const nearBottom = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 32
  if (force || nearBottom) logEl.scrollTop = logEl.scrollHeight
}

function clearChat() {
  if (state.busy) return
  closePop()
  state.wasmTurn = null
  state.turn = null
  if (state.model?.reset) state.model.reset()
  state.messages = []
  for (const el of logEl.querySelectorAll('.chat-msg')) el.remove()
  showEmpty()
  dock(false)
  setStatus('', null)
  updateComposer()
}

async function detectBackend() {
  if (!('gpu' in navigator)) return 'wasm'
  try {
    const adapter = (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) || (await navigator.gpu.requestAdapter())
    if (!adapter) return 'wasm'
    let info = {}
    try { info = adapter.info || {} } catch {}
    const desc = [info.description, info.device, info.vendor, info.architecture].filter(Boolean).join(' ')
    if (/swiftshader|llvmpipe|software/i.test(desc) || /swiftshader/i.test(String(info.architecture || ''))) return 'wasm'
    const maxBuf = Number(adapter.limits?.maxBufferSize || 0)
    const maxBind = Number(adapter.limits?.maxStorageBufferBindingSize || 0)
    if (maxBuf && maxBuf < ENGRAM_BYTES) return 'wasm'
    if (maxBind && maxBind < ENGRAM_BYTES) return 'wasm'
    return 'webgpu'
  } catch { return 'wasm' }
}

function concatBytes(a, b) {
  if (!a.length) return b
  if (!b.length) return a
  const out = new Uint8Array(a.length + b.length)
  out.set(a); out.set(b, a.length)
  return out
}

function parseSafetensorsHeader(bytes) {
  if (bytes.byteLength < 8) throw new Error('safetensors header truncated')
  const view = new DataView(bytes.buffer, bytes.byteOffset, 8)
  const headerLen = Number(view.getBigUint64(0, true))
  if (!Number.isFinite(headerLen) || headerLen < 2 || headerLen > 4 * 1024 * 1024) throw new Error('invalid safetensors header')
  if (bytes.byteLength < 8 + headerLen) return null
  const json = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLen)))
  const entries = Object.entries(json).filter(([k]) => k !== '__metadata__')
  let entry = json.weights || json.flat
  if (!entry && entries.length === 1) entry = entries[0][1]
  if (!entry || !Array.isArray(entry.data_offsets)) throw new Error('flat tensor not found in safetensors')
  return {
    headerLen,
    dataStart: 8 + headerLen + Number(entry.data_offsets[0]),
    dtype: String(entry.dtype || '').toUpperCase(),
    byteLength: Number(entry.data_offsets[1]) - Number(entry.data_offsets[0]),
  }
}

async function weightCache() {
  try {
    if (typeof caches !== 'undefined' && location.protocol !== 'file:') return await caches.open(WEIGHT_CACHE_NAME)
  } catch {}
  return null
}

async function hasCachedWeights() {
  const cache = await weightCache()
  if (!cache) return false
  try {
    const [model, engram] = await Promise.all([cache.match(URLS.model), cache.match(URLS.engram)])
    return !!(model && engram)
  } catch { return false }
}

async function clearCachedWeights() {
  const cache = await weightCache()
  if (!cache) return
  try { await Promise.all([cache.delete(URLS.model), cache.delete(URLS.engram)]) } catch {}
}

function readSavedCheckpoint() {
  try {
    const saved = JSON.parse(localStorage.getItem(CHECKPOINT_STORAGE_KEY) || 'null')
    return saved && typeof saved.model === 'string' && typeof saved.engram === 'string' ? saved : null
  } catch { return null }
}

function saveCheckpointInfo(info) {
  try { localStorage.setItem(CHECKPOINT_STORAGE_KEY, JSON.stringify(info)) } catch {}
}

async function fetchCheckpointInfo(signal) {
  try {
    const res = await fetch(HF_API_URL, { cache: 'no-store', signal })
    if (!res.ok) return null
    const data = await res.json()
    const siblings = Array.isArray(data.siblings) ? data.siblings : []
    const pick = name => siblings.find(s => s && s.rfilename === name)
    const model = pick('model_bf16.safetensors'), engram = pick('engram_bf16.safetensors')
    if (!model || !engram) return null
    const hash = s => (s.lfs && s.lfs.sha256) || s.blobId || ''
    const info = { model: hash(model), engram: hash(engram) }
    return info.model && info.engram ? info : null
  } catch { return null }
}

async function askNewerCheckpoint(signal) {
  setStatus(tr('newer_available'), null)
  const actions = document.createElement('div')
  actions.className = 'chat-newer-actions'
  const download = document.createElement('button')
  download.type = 'button'; download.className = 'press'; download.id = 'chat-newer-download'
  download.textContent = tr('download_new')
  const cached = document.createElement('button')
  cached.type = 'button'; cached.className = 'plain-button'; cached.id = 'chat-newer-cached'
  cached.textContent = tr('use_cached')
  actions.append(download, cached)
  if (statusEl) statusEl.append(actions)
  return new Promise(resolve => {
    let finished = false
    const onAbort = () => finish('abort')
    const finish = (choice) => {
      if (finished) return
      finished = true
      actions.remove()
      signal?.removeEventListener('abort', onAbort)
      resolve(choice)
    }
    download.addEventListener('click', () => finish('download'))
    cached.addEventListener('click', () => finish('cached'))
    if (signal) {
      if (signal.aborted) onAbort()
      else signal.addEventListener('abort', onAbort, { once: true })
    }
  })
}

async function fetchWithRetry(url, options = {}, tries = 6) {
  let lastErr = null
  for (let attempt = 0; attempt < tries; attempt++) {
    try {
      const response = await fetch(url, options)
      if (response.ok) return response
      const err = new Error(`HTTP ${response.status}`)
      if (response.status < 500 && response.status !== 408 && response.status !== 429) {
        err.noRetry = true
        throw err
      }
      lastErr = err
    } catch (e) {
      if (e?.name === 'AbortError' || e?.noRetry) throw e
      lastErr = e
    }
    if (attempt < tries - 1) {
      await new Promise(r => setTimeout(r, Math.min(8000, 500 * 2 ** attempt)))
    }
  }
  throw lastErr || new Error('network request failed')
}

async function fetchArrayBufferWithRetry(url, signal, tries = 6) {
  let lastErr = null
  for (let attempt = 0; attempt < tries; attempt++) {
    try {
      const response = await fetch(url, { signal })
      if (!response.ok) {
        const err = new Error(`HTTP ${response.status}`)
        if (response.status < 500 && response.status !== 408 && response.status !== 429) {
          err.noRetry = true
          throw err
        }
        throw err
      }
      return await response.arrayBuffer()
    } catch (e) {
      if (e?.name === 'AbortError' || e?.noRetry) throw e
      lastErr = e
    }
    if (attempt < tries - 1) {
      await new Promise(r => setTimeout(r, Math.min(8000, 500 * 2 ** attempt)))
    }
  }
  throw lastErr || new Error('network request failed')
}

async function openWeightStream(url, signal) {
  let cache = null
  try {
    if (typeof caches !== 'undefined' && location.protocol !== 'file:') cache = await caches.open('crowdgpt-weights-v1')
  } catch { cache = null }
  if (cache) {
    try {
      const hit = await cache.match(url)
      if (hit) return { response: hit, putPromise: null, cached: true }
    } catch {}
  }
  const response = await fetch(url, { signal })
  if (!response.ok) throw new Error(`weights HTTP ${response.status}`)
  if (cache && response.body) {
    try {
      const [pass, save] = response.body.tee()
      const putPromise = cache.put(url, new Response(save, { headers: { 'Content-Type': 'application/octet-stream' } })).catch(() => {})
      return { response: new Response(pass, { status: 200, headers: response.headers }), putPromise, cached: false }
    } catch {}
  }
  return { response, putPromise: null, cached: false }
}

async function streamWeightIntoWasm(wasm, url, ptr, expectedBytes, role, onProgress, signal) {
  let lastErr = null
  for (let attempt = 0; attempt < 6; attempt++) {
    try {
      return await streamWeightIntoWasmOnce(wasm, url, ptr, expectedBytes, role, onProgress, signal)
    } catch (e) {
      if (e?.name === 'AbortError') throw e
      lastErr = e
      if (attempt < 5) {
        setStatus(tr('retrying', { label: role === 'engram' ? tr('engram_label') : tr('model_label') }), null)
        await new Promise(r => setTimeout(r, Math.min(8000, 500 * 2 ** attempt)))
      }
    }
  }
  throw lastErr || new Error('weights download failed')
}

async function streamWeightIntoWasmOnce(wasm, url, ptr, expectedBytes, role, onProgress, signal) {
  const stream = await openWeightStream(url, signal)
  const response = stream.response
  if (!response.body) throw new Error('weights response has no stream')
  const reader = response.body.getReader()
  const memory = wasm.exports.memory
  const memBytes = new Uint8Array(memory.buffer, ptr, expectedBytes)
  let prefix = new Uint8Array(0)
  let header = null
  let written = 0
  let lastReport = 0
  const report = (force = false) => {
    const now = performance.now()
    if (force || now - lastReport > 80) {
      lastReport = now
      onProgress?.({ role, label: role, loaded: written, total: expectedBytes, cached: stream.cached })
    }
  }
  const writeData = (chunk) => {
    if (!chunk || !chunk.length) return
    if (written + chunk.length > expectedBytes) throw new Error('more weight bytes than expected')
    memBytes.set(chunk, written)
    written += chunk.length
    report()
  }
  try {
    while (!header) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
      const { done, value } = await reader.read()
      if (value) prefix = concatBytes(prefix, value)
      if (prefix.length >= 8) {
        header = parseSafetensorsHeader(prefix)
        if (header) {
          if (header.dtype !== 'BF16') throw new Error(`expected BF16 weights, got ${header.dtype}`)
          if (header.byteLength !== expectedBytes) throw new Error(`weight size mismatch (${header.byteLength} vs ${expectedBytes})`)
          if (prefix.length > header.dataStart) writeData(prefix.subarray(header.dataStart))
          prefix = null
          break
        }
      }
      if (done) throw new Error('safetensors header truncated')
    }
    while (true) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
      const { done, value } = await reader.read()
      if (done) break
      writeData(value)
    }
    if (written !== expectedBytes) throw new Error(`got ${written} weight bytes, expected ${expectedBytes}`)
    report(true)
    if (stream.putPromise) await stream.putPromise
  } catch (e) {
    try { await reader.cancel() } catch {}
    throw e
  }
}

async function createWasmModel(signal, onProgress) {
  setStatus(tr('wasm_load'), 0)
  const bytes = await fetchArrayBufferWithRetry(CHAT_ROOT + 'crowdgpt_chat.wasm?v=8755b447efca', signal)
  const { instance } = await WebAssembly.instantiate(bytes, {})
  const wasm = instance
  const w = wasm.exports
  waves.calm(true)
  setStatus(tr('wasm_memory'), 0)
  const modelPtr = w.alloc_buffer(MODEL_BYTES) >>> 0
  if (!modelPtr) throw new Error(tr('wasm_alloc'))
  setStatus(tr('wasm_load'), null)
  await streamWeightIntoWasm(wasm, URLS.model, modelPtr, MODEL_BYTES, 'model', onProgress, signal)
  const engramPtr = w.alloc_buffer(ENGRAM_BYTES) >>> 0
  if (!engramPtr) throw new Error(tr('wasm_alloc'))
  await streamWeightIntoWasm(wasm, URLS.engram, engramPtr, ENGRAM_BYTES, 'engram', onProgress, signal)
  if (!w.init_engine(modelPtr, engramPtr)) throw new Error('Could not initialise the WebAssembly model.')
  let previous = []
  return {
    kind: 'wasm',
    async nextLogits(ids) {
      let common = 0
      const n = Math.min(previous.length, ids.length)
      while (common < n && previous[common] === ids[common]) common++
      if (common < previous.length) {
        w.reset_engine()
        previous = []
        common = 0
      }
      let ptr = 0
      const todo = ids.length - common
      const showProgress = todo > 20
      const contextKey = state.prefillKind === 'conversation' ? 'context' : 'context_prompt'
      let lastUi = 0
      for (let i = common; i < ids.length; i++) {
        if (state.stopRequested) throw new DOMException('Aborted', 'AbortError')
        ptr = w.step_token(ids[i]) >>> 0
        if (!ptr) throw new Error('The WebAssembly model ran out of context.')
        if (showProgress) {
          const now = performance.now()
          if (now - lastUi > 80 || i === ids.length - 1) {
            lastUi = now
            setStatus(tr(contextKey, { n: i - common + 1, total: todo }), null)
          }
        }
        await new Promise(r => setTimeout(r, 0))
      }
      previous = Array.from(ids)
      return new Float32Array(w.memory.buffer, ptr, 65536).slice()
    },
    processedIds() { return previous.slice() },
    reset() { w.reset_engine(); previous = [] },
  }
}

async function createWebGpuModel(signal, onProgress) {
  const gpu = await window.CrowdGPTWebGPU.init()
  if (gpu.software) throw new Error('Software WebGPU')
  const kernels = await window.CrowdGPTWebGPUKernels.create(gpu)
  const cfg = window.CrowdGPTWebGPUModel.configFromMeta({ modelVersion: 'v1.7' })
  const weights = await window.CrowdGPTWebGPUModel.loadWeightsFromUrls(kernels, {
    urls: { model: URLS.model, engram: URLS.engram },
    config: cfg,
    signal,
    onProgress,
    onRetry(label, attempt) { setStatus(tr('retrying', { label }), null) },
  })
  return {
    kind: 'webgpu',
    async nextLogits(ids) {
      const out = await window.CrowdGPTWebGPUForward.forward(kernels, weights, {
        config: cfg, batch: 1, seq: ids.length,
        inputIds: Uint32Array.from(ids), targets: Uint32Array.from(ids),
        inference: true,
        yield: async () => { await new Promise(r => setTimeout(r, 0)) },
      })
      if (!out.lastLogits) throw new Error('The model returned no logits.')
      return out.lastLogits
    },
    reset() {},
    dispose() { try { weights.destroy() } catch {} },
  }
}

function overallProgress(loaded, total, fileBytes, base, stageTotal) {
  const pct = total > 0 ? Math.min(100, Math.round(1000 * loaded / total) / 10) : 0
  const overall = stageTotal > 0 ? Math.min(100, (base + (total > 0 ? loaded / total * fileBytes : 0)) / stageTotal * 100) : pct
  return { pct, overall }
}

async function ensureModel() {
  if (state.model) return state.model
  if (state.loading) return state.loading
  state.loading = (async () => {
    state.abort = new AbortController()
    const signal = state.abort.signal
    try {
      setStatus(tr('checking'), 0)
      const backend = state.detected || (state.detected = await detectBackend())
      setChip(backend)
      setNote(backend === 'webgpu' ? tr('note_webgpu') : tr('note_wasm'))
      const hadCachedWeights = await hasCachedWeights()
      const latestCheckpoint = await fetchCheckpointInfo(signal)
      let useCachedWeights = hadCachedWeights
      if (hadCachedWeights && latestCheckpoint) {
        const saved = readSavedCheckpoint()
        const newer = !saved || saved.model !== latestCheckpoint.model || saved.engram !== latestCheckpoint.engram
        if (newer) {
          const choice = await askNewerCheckpoint(signal)
          if (choice === 'abort') throw new DOMException('Aborted', 'AbortError')
          if (choice === 'download') {
            await clearCachedWeights()
            useCachedWeights = false
          } else if (choice === 'cached') {
            saveCheckpointInfo(latestCheckpoint)
          }
        }
      }
      setStatus(tr('tokenizer'), 0)
      if (!window.CrowdGPTWebGPUTokenizer) throw new Error('Tokenizer module missing.')
      const tokenizer = await window.CrowdGPTWebGPUTokenizer.load(URLS.tokenizer)
      state.tokenizer = tokenizer
      const totalAll = TOKENIZER_BYTES + MODEL_BYTES + ENGRAM_BYTES
      const baseModel = TOKENIZER_BYTES
      const baseEngram = TOKENIZER_BYTES + MODEL_BYTES
      const onProgress = (p) => {
        if (!p) return
        const label = p.label || ''
        const isEngram = p.role === 'engram' || /engram/i.test(label) || /engram/i.test(p.phase || '')
        const base = isEngram ? baseEngram : baseModel
        const fileBytes = isEngram ? ENGRAM_BYTES : MODEL_BYTES
        const o = overallProgress(p.loaded || 0, p.total || 0, fileBytes, base, totalAll)
        const niceLabel = isEngram ? tr('engram_label') : tr('model_label')
        waves.calm(useCachedWeights || !!p.cached || o.overall >= 99)   // from the cache into memory is work for the device, a download isn't
        if (p.cached) setStatus(tr('cached'), o.overall)
        else setStatus(tr('downloading', { label: niceLabel, pct: o.pct.toFixed(0) }), o.overall)
      }
      let model
      try {
        if (backend === 'webgpu') {
          if (!window.CrowdGPTWebGPU || !window.CrowdGPTWebGPUKernels || !window.CrowdGPTWebGPUModel || !window.CrowdGPTWebGPUForward) throw new Error('WebGPU module missing.')
          waves.calm(true)
          setStatus(tr('webgpu_load'), 0)
          model = await createWebGpuModel(signal, onProgress)
        } else {
          model = await createWasmModel(signal, onProgress)
        }
      } catch (e) {
        if (e?.name === 'AbortError') throw e
        if (backend === 'webgpu') {
          console.warn('WebGPU chat failed, trying WebAssembly', e)
          setChip('wasm')
          setNote(tr('note_wasm'))
          setStatus(tr('webgpu_failed'), 0)
          model = await createWasmModel(signal, onProgress)
        } else throw e
      }
      state.backend = model.kind
      state.model = model
      if (latestCheckpoint && !useCachedWeights) saveCheckpointInfo(latestCheckpoint)
      setChip(model.kind)
      setStatus('', null)
      return model
    } catch (e) {
      state.abort = null
      throw e
    } finally {
      state.loading = null
    }
  })()
  return state.loading
}

const IDENTITY_PROMPT = 'You are Crowd-v1.7. When asked who you are, say: I am Crowd-v1.7, an open-source language model developed by CrowdGPT.'
const PARAM_PROMPT = 'When asked how many parameters you have, say: I have about 1.01 billion parameters: 661 million in the core model and 350 million in the engram table.'
const IDENTITY_RE = /(?:\bwho\s+(?:are|r)\s+you\b|\bwhat\s+(?:model|ai|llm|chatbot|assistant)\s+are\s+you\b|\bwho\s+(?:made|created|built|trained)\s+you\b|\bwhat(?:'s| is)\s+your\s+name\b|\bare\s+you\s+(?:crowd|gpt|chatgpt|llama|qwen|claude)\b|\bqui\s+es[-\s]?tu\b|\bqui\s+t['’]a\s+(?:créé|fait|construit)\b|\bcomment\s+tu\s+t['’]appelles\b|\btu\s+es\s+qui\b|\bcu[aá]l\s+es\s+tu\s+nombre\b|\bqui[eé]n\s+eres\b|\bqual\s+(?:é|e)\s+o\s+seu\s+nome\b|\b你是谁\b|\b你叫什么\b|\bお名前は\b)/i
const PARAM_RE = /param[eè]tr|paramet|参数|パラメータ|how (big|large)|model size|taille du mod/i

function systemPromptFor(messages) {
  let lastUser = ''
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role !== 'assistant') {
      lastUser = String(messages[i].content || '')
      break
    }
  }
  const parts = []
  if (IDENTITY_RE.test(lastUser)) parts.push(IDENTITY_PROMPT)
  if (PARAM_RE.test(lastUser)) parts.push(PARAM_PROMPT)
  return parts.join(' ')
}

function formatChat(messages, thinking = true) {
  let out = '<|begin_of_text|>'
  const system = systemPromptFor(messages)
  const all = system ? [{ role: 'system', content: system }, ...messages] : messages.slice()
  for (const m of all) {
    const role = m.role === 'assistant' ? 'assistant' : (m.role === 'system' ? 'system' : 'user')
    let content = String(m.content || '').trim().replace(/<\|/g, '< |')
    if (role === 'assistant') {
      content = content.replace(/<think>([\s\S]*?)<\/think>/g, (_, body) => {
        const b = body.trim()
        return '<|think|>\n' + (b ? b + '\n' : '') + '<|/think|>'
      })
    }
    out += `<|im_start|>${role}\n${content}<|im_end|>\n`
  }
  out += '<|im_start|>assistant\n<|think|>\n'
  if (!thinking) out += '<|/think|>\n'
  return out
}

function formatRaw(messages) {
  return messages
    .map(m => String(m.content || '').trim())
    .filter(Boolean)
    .join('\n\n')
}

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')
}

function renderRich(text) {
  let h = escapeHtml(text)
  h = h.replace(/```([\s\S]*?)```/g, (_, body) => '<pre><code>' + body.replace(/^\n+|\n+$/g, '') + '</code></pre>')
  h = h.replace(/`([^`\n]+)`/g, '<code>$1</code>')
  h = h.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>')
  h = h.replace(/^#{2,4} (.+)$/gm, '<strong>$1</strong>')
  return h
}

function chosenMaxTokens() {
  const raw = Number.parseInt(maxTokensEl?.value || '', 10)
  const n = Number.isFinite(raw) ? raw : MAX_NEW_TOKENS
  return Math.max(16, Math.min(512, Math.round(n)))
}

function chosenTemperature() {
  const raw = Number.parseFloat(String(temperatureEl?.value ?? '').replace(',', '.'))
  const t = Number.isFinite(raw) ? raw : 0.8
  return Math.round(Math.max(0, Math.min(2, t)) * 100) / 100
}

function promptIds(history, maxNew, thinking = true, raw = false) {
  const tok = state.tokenizer
  let start = 0
  const format = (messages) => raw ? formatRaw(messages) : formatChat(messages, thinking)
  let ids = tok.encodeIds(format(history))
  const limit = Math.max(64, MAX_CONTEXT - maxNew)
  while (ids.length > limit && start + 2 <= history.length - 1) {
    start += 2
    ids = tok.encodeIds(format(history.slice(start)))
  }
  if (ids.length > limit) ids = ids.slice(ids.length - Math.max(32, limit))
  return ids
}

const REPETITION_PENALTY = 1.15
const REPETITION_WINDOW = 256

function applyRepetitionPenalty(logits, ids, penalty = REPETITION_PENALTY, window = REPETITION_WINDOW) {
  if (!(penalty > 1) || !ids || !ids.length) return
  const seen = new Set()
  const start = Math.max(0, ids.length - window)
  for (let i = start; i < ids.length; i++) seen.add(ids[i])
  for (const id of seen) {
    if (id < 0 || id >= logits.length) continue
    const v = logits[id]
    if (v > 0) logits[id] = v / penalty
    else if (v < 0) logits[id] = v * penalty
  }
}

function sampleToken(logits, temperature = 0.8, topP = 0.9) {
  const N = logits.length
  let best = 0
  for (let i = 1; i < N; i++) if (logits[i] > logits[best]) best = i
  if (!(temperature > 0.01)) return best
  const order = new Array(N)
  for (let i = 0; i < N; i++) order[i] = i
  order.sort((a, b) => logits[b] - logits[a])
  const K = 64
  const max = logits[order[0]]
  const invT = 1 / temperature
  const cand = []
  let sum = 0
  for (let k = 0; k < K && k < N; k++) {
    const id = order[k]
    const p = Math.exp((logits[id] - max) * invT)
    cand.push([id, p])
    sum += p
  }
  let keep = cand.length
  let cum = 0
  const thresh = topP * sum
  for (let i = 0; i < cand.length; i++) {
    cum += cand[i][1]
    if (cum >= thresh) { keep = i + 1; break }
  }
  let total = 0
  for (let i = 0; i < keep; i++) total += cand[i][1]
  let r = Math.random() * total
  for (let i = 0; i < keep; i++) {
    r -= cand[i][1]
    if (r <= 0) return cand[i][0]
  }
  return cand[keep - 1][0]
}

/* What the model itself thought of a token, before temperature: its probability and the runners-up. */
function describeChoice(logits, chosen, tok) {
  let max = -Infinity
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i]
  let sum = 0
  const top = []
  for (let i = 0; i < logits.length; i++) {
    const p = Math.exp(logits[i] - max)
    sum += p
    if (top.length < 8 || p > top[top.length - 1].p) {
      let at = top.length
      while (at > 0 && top[at - 1].p < p) at--
      top.splice(at, 0, { id: i, p })
      if (top.length > 8) top.pop()
    }
  }
  const usable = (o) => o.id !== chosen && o.p / sum >= .02 && !STOP_IDS.has(o.id) && !tok.added?.has(o.id) && !tok.decodeIds([o.id]).includes('\uFFFD')
  return {
    id: chosen,
    p: Math.exp(logits[chosen] - max) / sum,
    others: top.filter(usable).slice(0, 4).map(o => ({ id: o.id, p: o.p / sum })),
  }
}

const percent = (p) => p >= .995 ? '>99%' : p < .01 ? '<1%' : Math.round(p * 100) + '%'
const label = (id) => {
  const text = state.tokenizer.decodeIds([id])
  return text.trim() || (text.includes('\n') ? '↵' : '␣')
}
let pinned = null, pinnedAt = 0
function closePop() {
  if (!pinned) return
  const view = pinned
  pinned = null
  popEl.hidden = true
  view.mark(-1)
}

/* One reply on the page: reasoning, answer, a bar per token, and the buttons under it. */
function createReplyView(body, actions) {
  const tok = state.tokenizer
  const make = (tag, cls) => { const el = document.createElement(tag); el.className = cls; return el }
  const button = (key, run) => {
    const b = make('button', 'chat-quiet')
    b.type = 'button'; b.textContent = tr(key); b.addEventListener('click', run)
    return b
  }
  const think = make('details', 'chat-think'), thinkSummary = document.createElement('summary'), thinkText = make('div', 'chat-think-text')
  think.append(thinkSummary, thinkText); think.hidden = true
  const answer = make('div', 'chat-answer')
  const bars = make('div', 'chat-bars')
  bars.hidden = true; bars.tabIndex = 0
  bars.setAttribute('role', 'slider'); bars.setAttribute('aria-label', tr('bars')); bars.setAttribute('aria-valuemin', '1')
  const under = make('div', 'chat-under'), key = make('span', 'chat-key'), paths = make('span', 'chat-paths'), pathText = make('span', '')
  key.textContent = tr('bars')
  const prev = button('path_prev', () => actions.show(-1)), next = button('path_next', () => actions.show(1))
  for (const [b, sign] of [[prev, '‹'], [next, '›']]) { b.setAttribute('aria-label', b.textContent); b.textContent = sign }
  paths.append(prev, pathText, next)
  const copy = button('copy', async () => {
    try { await navigator.clipboard.writeText(text().trim()); copy.textContent = tr('copied') } catch {}
    setTimeout(() => { copy.textContent = tr('copy') }, 1400)
  })
  const again = button('again', () => actions.again())
  under.append(key, paths, copy, again); under.hidden = true
  body.textContent = ''
  body.append(think, answer, bars, under)

  let gen = [], tokens = [], pieces = [], decoded = '', at = -1, locked = false
  const text = () => pieces.join('').replace(/^\s+/, '')
  const nodes = (i) => answer.querySelectorAll(`[data-t="${i}"]`)

  /* A token can end in the middle of a character, so each piece is what the text grew by. */
  function grow() {
    tokens = gen.filter(t => t.part === 'answer')
    for (let i = pieces.length; i < tokens.length; i++) {
      const now = tok.decodeIds(tokens.slice(0, i + 1).map(t => t.id)).replace(/\uFFFD+$/, '')
      pieces.push(now.startsWith(decoded) ? now.slice(decoded.length) : '')
      decoded = now
      const bar = make('div', 'chat-bar'), doubt = 1 - tokens[i].p
      bar.style.setProperty('--u', doubt < .06 ? 0 : doubt.toFixed(3))
      bar.append(document.createElement('i'), document.createElement('b'), document.createElement('i'))
      bars.append(bar)
    }
    bars.dataset.dense = tokens.length > 190 ? 2 : tokens.length > 56 ? 1 : 0
  }
  /* Markdown only removes characters, so walking both texts together finds the token behind each letter. */
  function tagTokens() {
    const src = pieces.join(''), ends = []
    let n = 0, pos = 0, token = 0
    for (const piece of pieces) ends.push(n += piece.length)
    const walk = document.createTreeWalker(answer, NodeFilter.SHOW_TEXT), texts = []
    while (walk.nextNode()) texts.push(walk.currentNode)
    const now = performance.now()
    for (const node of texts) {
      const parts = []
      for (const ch of node.data) {
        const hit = src.indexOf(ch, pos)
        if (hit >= 0) { pos = hit + ch.length; while (ends[token] <= hit) token++ }
        const lastPart = parts[parts.length - 1]
        if (lastPart && lastPart.t === token) lastPart.s += ch
        else parts.push({ t: token, s: ch })
      }
      const out = document.createDocumentFragment()
      for (const { t, s } of parts) {
        const space = s.match(/^\s*/)[0]
        if (space) out.append(space)
        if (space.length === s.length || !tokens[t]) { if (space.length < s.length) out.append(s.slice(space.length)); continue }
        const el = make('span', 'chat-t'), age = now - (tokens[t].born || 0)
        el.dataset.t = t; el.textContent = s.slice(space.length)
        if (tokens[t].p < .5 && tokens[t].others.length) el.classList.add('open')
        if (age < 420) { el.classList.add('new'); el.style.animationDelay = -age + 'ms' }
        out.append(el)
      }
      node.replaceWith(out)
    }
  }

  function render(list, inThink) {
    gen = list
    const stick = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 60
    grow()
    const thought = tok.decodeIds(gen.filter(t => t.part === 'think').map(t => t.id)).trim(), said = text()
    think.hidden = !thought
    if (thought) {
      thinkSummary.textContent = inThink ? tr('thinking') : tr('reasoning')
      thinkText.innerHTML = renderRich(thought)
      if (inThink || !said) think.open = true
      else if (!think.dataset.done) { think.open = false; think.dataset.done = '1' }
    }
    answer.innerHTML = renderRich(said)
    answer.hidden = !said
    if (said) tagTokens()
    bars.hidden = !said
    bars.setAttribute('aria-valuemax', tokens.length || 1)
    if (stick) logEl.scrollTop = logEl.scrollHeight
    return said.trim() || thought
  }
  function clear() {
    at = -1; pieces = []; decoded = ''; bars.textContent = ''; answer.textContent = ''; delete think.dataset.done
  }
  function mark(i) {
    for (const el of body.querySelectorAll('.on')) el.classList.remove('on')
    at = i
    if (i < 0 || !tokens[i]) { if (!state.busy) waves.set({ sep: 0 }); return }
    for (const el of nodes(i)) el.classList.add('on')
    bars.children[i].classList.add('on')
    bars.setAttribute('aria-valuenow', i + 1)
    bars.setAttribute('aria-valuetext', label(tokens[i].id) + ', ' + percent(tokens[i].p))
    if (!state.busy) waves.set({ sep: Math.min(1, (1 - tokens[i].p) * 1.35) })
  }
  function open(i, byKey) {
    closePop()
    const t = tokens[i]
    if (!t || state.busy) return
    mark(i); pinned = view; pinnedAt = logEl.scrollTop; popEl.textContent = ''
    const row = (tag, o) => {
      const el = document.createElement(tag), name = document.createElement('span'), chance = document.createElement('em')
      el.style.setProperty('--p', o.p)
      name.textContent = label(o.id); chance.textContent = percent(o.p)
      el.append(name, chance); popEl.append(el)
      return el
    }
    row('div', t)
    for (const o of t.others) {
      if (locked) { row('div', o).className = 'other'; continue }
      const b = row('button', o)
      b.type = 'button'
      b.addEventListener('click', () => actions.fork(gen.indexOf(t), o))
    }
    const hint = document.createElement('p')
    hint.textContent = !t.others.length ? tr('no_other') : locked ? '' : tr('pick_other')
    if (hint.textContent) popEl.append(hint)
    popEl.hidden = false
    const near = (nodes(i)[0] || bars.children[i]).getBoundingClientRect(), h = popEl.offsetHeight, w = popEl.offsetWidth
    const above = near.top - h - 8
    popEl.style.left = Math.max(10, Math.min(innerWidth - w - 10, near.left)) + 'px'
    popEl.style.top = (above > cardEl.getBoundingClientRect().top ? above : Math.max(10, Math.min(near.bottom + 8, innerHeight - h - 10))) + 'px'
    if (byKey) popEl.querySelector('button')?.focus()
  }
  const barAt = (e) => {
    const box = bars.getBoundingClientRect()
    return Math.max(0, Math.min(tokens.length - 1, Math.floor((e.clientX - box.left) / box.width * tokens.length)))
  }
  const from = (e) => { const el = e.target.closest?.('[data-t]'); return el ? Number(el.dataset.t) : -1 }
  const free = () => !pinned && !state.busy
  bars.addEventListener('pointermove', (e) => { if (free()) mark(barAt(e)) })
  bars.addEventListener('pointerleave', () => { if (free() && document.activeElement !== bars) mark(-1) })
  bars.addEventListener('click', (e) => open(barAt(e)))
  bars.addEventListener('focus', () => { if (free() && at < 0 && bars.matches(':focus-visible')) mark(0) })
  bars.addEventListener('blur', () => { if (free()) mark(-1) })
  bars.addEventListener('keydown', (e) => {
    const step = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[e.key]
    if (step || e.key === 'Home' || e.key === 'End') {
      e.preventDefault(); closePop()
      mark(e.key === 'Home' ? 0 : e.key === 'End' ? tokens.length - 1 : Math.max(0, Math.min(tokens.length - 1, at + step)))
    } else if ((e.key === 'Enter' || e.key === ' ') && at >= 0) { e.preventDefault(); open(at, true) }
  })
  answer.addEventListener('pointerover', (e) => { if (free()) mark(from(e)) })
  answer.addEventListener('pointerleave', () => { if (free()) mark(-1) })
  answer.addEventListener('click', (e) => { const i = from(e); if (i >= 0 && !String(getSelection())) open(i) })

  const view = {
    el: body, render, clear, mark, text,
    focus: () => bars.focus(),
    say(message) { answer.textContent = message; answer.hidden = false; bars.hidden = true },
    working() { under.hidden = true },
    done(n, total) {
      under.hidden = locked && !tokens.length
      key.hidden = copy.hidden = !tokens.length
      paths.hidden = total < 2 || locked
      pathText.textContent = tr('path', { n, total })
      prev.disabled = n <= 1; next.disabled = n >= total
      again.hidden = locked
    },
    lock() { locked = true; paths.hidden = again.hidden = true; if (!tokens.length) under.hidden = true },
    /* the words after a fork leave one by one, last first */
    async drop(genIndex) {
      const first = gen.slice(0, genIndex).filter(t => t.part === 'answer').length
      if (matchMedia('(prefers-reduced-motion:reduce)').matches) return
      for (let i = tokens.length - 1; i >= first; i--) {
        for (const el of nodes(i)) el.classList.add('gone')
        bars.children[i].style.setProperty('--u', 0)
        if (i % Math.ceil((tokens.length - first) / 24) === 0) await new Promise(r => setTimeout(r, 9))
      }
      await new Promise(r => setTimeout(r, 180))
    },
  }
  return view
}

/* A turn keeps every path the reply has taken. Only the last turn can still branch, because later ones build on it. */
function createTurn(assistant, body, history) {
  const model = state.model, tok = state.tokenizer
  const thinking = thinkingEl ? thinkingEl.checked : true
  const raw = templateEl ? templateEl.checked : false
  const maxNew = chosenMaxTokens()
  state.prefillKind = history.length > 1 ? 'conversation' : 'prompt'
  let prompt = null
  const before = state.wasmTurn
  const system = systemPromptFor(history)
  if (!raw && model.kind === 'wasm' && before && before.system === system && history.length === before.history.length + 2 &&
      history[before.history.length] === before.assistant &&
      history[before.history.length + 1].role === 'user' &&
      before.history.every((m, i) => history[i] === m)) {
    const content = String(history[history.length - 1].content || '').trim().replace(/<\|/g, '< |')
    const suffix = `<|im_end|>\n<|im_start|>user\n${content}<|im_end|>\n<|im_start|>assistant\n<|think|>\n` +
      (thinking ? '' : '<|/think|>\n')
    const candidate = before.processed.concat(before.pending, tok.encodeIds(suffix))
    if (candidate.length <= Math.max(64, MAX_CONTEXT - maxNew)) prompt = candidate
  }
  if (!prompt) prompt = promptIds(history, maxNew, thinking, raw)
  const turn = { assistant, history, prompt, thinking, raw, paths: [[]], current: 0, view: null }
  turn.view = createReplyView(body, {
    fork: (index, other) => forkTurn(turn, index, other),
    again: () => newPath(turn, []),
    show: (step) => showPath(turn, turn.current + step),
  })
  return turn
}

const THINK_START = 65480, THINK_END = 65481
async function generateReply(turn) {
  const tok = state.tokenizer, model = state.model, { view, assistant, thinking, raw } = turn
  const gen = turn.paths[turn.current], ids = turn.prompt.concat(gen.map(t => t.id))
  const maxNew = chosenMaxTokens(), temperature = chosenTemperature()
  const end = Math.min(Math.max(gen.length, MAX_CONTEXT - turn.prompt.length), gen.length + maxNew)
  const guard = Math.min(16, Math.max(0, maxNew - 4))
  let inThink = thinking && !raw, started = false
  for (const t of gen) { if (t.id === THINK_START) inThink = true; else if (t.id === THINK_END) inThink = false }
  waves.off()
  view.working()
  if (gen.length) assistant.content = view.render(gen, inThink)
  while (gen.length < end) {
    if (state.stopRequested) break
    setStatus(tr('generating', { n: gen.length }), null)
    const logits = await model.nextLogits(ids)
    if (thinking && !raw && gen.length < guard) logits[THINK_END] = -Infinity
    started = true
    const sampleLogits = logits.slice()
    applyRepetitionPenalty(sampleLogits, ids.slice(turn.prompt.length))
    const next = sampleToken(sampleLogits, temperature)
    if (STOP_IDS.has(next)) break
    const t = describeChoice(logits, next, tok)
    if (next === THINK_START) inThink = true
    else if (next === THINK_END) inThink = false
    else if (!tok.added?.has(next)) t.part = inThink ? 'think' : 'answer'
    t.born = performance.now()
    ids.push(next); gen.push(t)
    assistant.content = view.render(gen, inThink)
    await new Promise(r => setTimeout(r, 0))
  }
  if (!assistant.content) {
    assistant.content = state.stopRequested ? tr('stopped_reply') : tr('empty_reply')
    view.say(assistant.content)
  } else view.render(gen, false)
  state.wasmTurn = null
  if (!raw && model.kind === 'wasm' && started) {
    const processed = model.processedIds ? model.processedIds() : ids
    state.wasmTurn = { history: turn.history, assistant, system: systemPromptFor(turn.history), processed: processed.slice(), pending: ids.slice(processed.length) }
  }
}

/* Everything that makes the model work goes through here, so stopping and errors behave the same. */
async function work(assistant, body, run) {
  state.busy = true
  state.stopRequested = false
  closePop()
  updateComposer()
  try {
    await run()
    setStatus('', null)
  } catch (e) {
    state.wasmTurn = null
    const say = (message) => { if (state.turn?.assistant === assistant) state.turn.view.say(message); else body.textContent = message }
    if (e?.name === 'AbortError') {
      if (!assistant.content) { assistant.content = tr('stopped_reply'); say(assistant.content) }
    } else {
      console.error(e)
      assistant.content = tr('load_error', { message: e?.message || String(e) })
      say(assistant.content)
    }
    setStatus('', null)
  } finally {
    body.classList.remove('pending')
    cardEl.classList.remove('is-loading')
    state.busy = false
    state.stopRequested = false
    state.abort = null
    waves.rest()
    hideEmpty()
    dock(true)
    if (state.turn?.assistant === assistant) state.turn.view.done(state.turn.current + 1, state.turn.paths.length)
    updateComposer()
    scrollLog()
  }
}

async function submitPrompt(text) {
  text = String(text || '').trim()
  if (!text || state.busy) return
  state.turn?.view.lock()
  state.turn = null
  state.messages.push({ role: 'user', content: text })
  appendMessage('user', text)
  inputEl.value = ''
  inputEl.style.height = 'auto'
  const assistant = { role: 'assistant', content: '' }
  const body = appendMessage('assistant', '', true)
  state.messages.push(assistant)
  const history = state.messages.slice(0, -1)
  await work(assistant, body, async () => {
    if (!state.model) {
      /* the symbol fills with cells while the weights arrive */
      dock(false); showEmpty(); cardEl.classList.add('is-loading'); waves.set({ fill: 0, wob: .3 })
      setStatus(tr('first_load'), null)
      await ensureModel()
      waves.calm(false); waves.set({ fill: 1 }); waves.pulse(1, 0, 520)
      await new Promise(r => setTimeout(r, 500))
      cardEl.classList.remove('is-loading')
    }
    hideEmpty(); dock(true); scrollLog(true)
    state.turn = createTurn(assistant, body, history)
    body.classList.remove('pending')
    await generateReply(state.turn)
  })
}

function newPath(turn, start) {
  if (state.busy || state.turn !== turn) return
  turn.paths.push(start)
  turn.current = turn.paths.length - 1
  turn.assistant.content = ''
  return work(turn.assistant, turn.view.el, async () => { turn.view.clear(); await generateReply(turn) })
}
async function forkTurn(turn, index, other) {
  if (state.busy || state.turn !== turn || index < 0) return
  const old = turn.paths[turn.current], was = old[index]
  const others = [{ id: was.id, p: was.p }, ...was.others.filter(o => o.id !== other.id)].sort((a, b) => b.p - a.p)
  const start = old.slice(0, index).concat({ id: other.id, p: other.p, part: was.part, others, born: performance.now() + 250 })
  closePop()
  state.busy = true
  updateComposer()
  await turn.view.drop(index)
  state.busy = false
  return newPath(turn, start)
}
function showPath(turn, n) {
  if (state.busy || state.turn !== turn || !turn.paths[n]) return
  closePop()
  turn.current = n
  state.wasmTurn = null
  turn.view.clear()
  turn.assistant.content = turn.view.render(turn.paths[n], false)
  if (!turn.assistant.content) { turn.assistant.content = tr('empty_reply'); turn.view.say(turn.assistant.content) }
  turn.view.done(n + 1, turn.paths.length)
}

inputEl.addEventListener('input', () => {
  inputEl.style.height = 'auto'
  inputEl.style.height = Math.min(160, inputEl.scrollHeight) + 'px'
  updateComposer()
  waves.tick()
})
inputEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault()
    if (!sendEl.disabled) formEl.requestSubmit()
  }
})
formEl.addEventListener('submit', (e) => {
  e.preventDefault()
  submitPrompt(inputEl.value)
})
stopEl.addEventListener('click', () => {
  state.stopRequested = true
  if (state.loading && state.abort) state.abort.abort()
  setStatus(tr('stopped'), null)
})
clearEl.addEventListener('click', clearChat)
try {
  const saved = Number.parseInt(localStorage.getItem('crowd_chat_max_tokens') || '', 10)
  if (maxTokensEl && Number.isFinite(saved)) maxTokensEl.value = String(Math.max(16, Math.min(512, saved)))
  if (temperatureEl) {
    const savedT = Number.parseFloat(String(localStorage.getItem('crowd_chat_temperature') || '').replace(',', '.'))
    if (Number.isFinite(savedT)) temperatureEl.value = String(Math.min(2, Math.max(0, savedT)))
  }
  if (thinkingEl) {
    const savedEnable = localStorage.getItem('crowd_chat_enable_thinking')
    const savedDisable = localStorage.getItem('crowd_chat_disable_thinking')
    const oldThinking = localStorage.getItem('crowd_chat_thinking')
    let enabled = true
    if (savedEnable !== null) enabled = savedEnable !== '0'
    else if (savedDisable !== null) enabled = savedDisable !== '1'
    else if (oldThinking !== null) enabled = oldThinking !== '0'
    thinkingEl.checked = enabled
  }
  if (templateEl) templateEl.checked = localStorage.getItem('crowd_chat_disable_template') === '1'
} catch {}
maxTokensEl?.addEventListener('change', () => {
  maxTokensEl.value = String(chosenMaxTokens())
  try { localStorage.setItem('crowd_chat_max_tokens', maxTokensEl.value) } catch {}
})
const showTemperature = () => { if (temperatureOutEl) temperatureOutEl.textContent = chosenTemperature().toFixed(1) }
temperatureEl?.addEventListener('input', () => { showTemperature(); waves.tick(.15 + chosenTemperature() * .35, 340) })
temperatureEl?.addEventListener('change', () => {
  temperatureEl.value = String(chosenTemperature())
  try { localStorage.setItem('crowd_chat_temperature', temperatureEl.value) } catch {}
})
thinkingEl?.addEventListener('change', () => {
  try { localStorage.setItem('crowd_chat_enable_thinking', thinkingEl.checked ? '1' : '0') } catch {}
})
templateEl?.addEventListener('change', () => {
  try { localStorage.setItem('crowd_chat_disable_template', templateEl.checked ? '1' : '0') } catch {}
})
for (const btn of document.querySelectorAll('[data-prompt]')) {
  btn.addEventListener('click', () => {
    inputEl.value = btn.dataset.prompt
    inputEl.dispatchEvent(new Event('input'))
    inputEl.focus()
  })
}

seatEl.setAttribute('aria-label', tr('wave'))
seatEl.addEventListener('click', () => waves.burst())
popEl.setAttribute('aria-label', tr('considered'))
document.addEventListener('pointerdown', (e) => {
  if (pinned && !popEl.contains(e.target) && !pinned.el.contains(e.target)) closePop()
})
document.addEventListener('keydown', (e) => {
  if (e.key !== 'Escape') return
  if (pinned) { const back = pinned; closePop(); back.focus() }
  else if (state.busy) stopEl.click()
})
logEl.addEventListener('scroll', () => { if (Math.abs(logEl.scrollTop - pinnedAt) > 24) closePop() }, { passive: true })
window.CrowdGPTWebChat = { state, submitPrompt, clearChat }

setChip('checking')
showTemperature()
updateComposer()
fitChatCard()
requestAnimationFrame(fitChatCard)
window.addEventListener('resize', fitChatCard)
new ResizeObserver(() => requestAnimationFrame(fitChatCard)).observe(document.body)   // the notice at the top can be hidden
if (document.fonts?.ready) document.fonts.ready.then(fitChatCard).catch(() => {})
detectBackend().then((b) => {
  state.detected = b
  setChip(b)
  setNote(b === 'webgpu' ? tr('note_webgpu') : tr('note_wasm'))
}).catch(() => { state.detected = 'wasm'; setChip('wasm'); setNote(tr('note_wasm')) })
}
