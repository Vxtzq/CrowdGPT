/* Byte-level BPE tokenizer for Crowd-v1.7 chat (encoding and decoding). */
{
const TOKENIZER_URL = 'https://huggingface.co/Vxtzq/Crowd-v1.6/resolve/main/tokenizer.json'
const TOKENIZER_URL_V17 = 'https://huggingface.co/CrowdGPT/Crowd-v1.7/resolve/main/tokenizer.json'
const CACHE_NAME = 'crowdgpt-tokenizer-v1'
let loading = null
let loadingUrl = null
let cached = null
let cachedUrl = null

function buildByteMap() {
  const bs = []
  for (let b = 33; b <= 126; b++) bs.push(b)
  for (let b = 161; b <= 172; b++) bs.push(b)
  for (let b = 174; b <= 255; b++) bs.push(b)
  const cs = bs.slice()
  let n = 0
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b)
      cs.push(256 + n)
      n += 1
    }
  }
  const byCode = new Map()
  const byteChar = new Array(256)
  for (let i = 0; i < bs.length; i++) {
    byCode.set(cs[i], bs[i])
    byteChar[bs[i]] = String.fromCodePoint(cs[i])
  }
  return { byCode, byteChar }
}

function parseMerges(merges) {
  const ranks = new Map()
  for (let i = 0; i < merges.length; i++) {
    const m = merges[i]
    let a, b
    if (Array.isArray(m)) { a = m[0]; b = m[1] }
    else {
      const s = String(m)
      const sp = s.indexOf(' ')
      a = s.slice(0, sp); b = s.slice(sp + 1)
    }
    if (a != null && b != null) ranks.set(a + '\u0000' + b, i)
  }
  return ranks
}

async function load(url = TOKENIZER_URL) {
  if (cached && cachedUrl === url) return cached
  if (loading && loadingUrl === url) return loading
  loadingUrl = url
  loading = (async () => {
    let response = null
    const canCache = (() => { try { return typeof caches !== 'undefined' && location.protocol !== 'file:' } catch { return false } })()
    try {
      if (canCache) {
        const cache = await caches.open(CACHE_NAME)
        response = await cache.match(url)
      }
    } catch {}
    let json = null
    for (let attempt = 0; attempt < 6; attempt++) {
      try {
        if (!response) {
          response = await fetch(url)
          if (!response.ok) throw new Error(`Tokenizer HTTP ${response.status}`)
          try {
            if (canCache) {
              const cache = await caches.open(CACHE_NAME)
              await cache.put(url, response.clone())
            }
          } catch {}
        }
        json = await response.json()
        break
      } catch (e) {
        if (e?.name === 'AbortError' || attempt === 5) throw e
        response = null
        await new Promise(r => setTimeout(r, Math.min(8000, 500 * 2 ** attempt)))
      }
    }
    const vocabObj = json.model?.vocab || {}
    const idToToken = []
    const vocab = new Map()
    let maxId = 0
    for (const [token, id] of Object.entries(vocabObj)) {
      idToToken[id] = token
      vocab.set(token, id)
      if (id > maxId) maxId = id
    }
    const added = new Map()
    const addedByContent = new Map()
    for (const item of json.added_tokens || []) {
      added.set(item.id, item.content)
      addedByContent.set(item.content, item.id)
      idToToken[item.id] = item.content
      if (item.id > maxId) maxId = item.id
    }
    const { byCode, byteChar } = buildByteMap()
    cached = {
      idToToken, added, addedByContent, vocab, ranks: parseMerges(json.model?.merges || []),
      byteMap: byCode, byteChar, maxId,
      tokenText: (id) => tokenText(id),
      decodeIds: (ids) => decodeIds(ids),
      encodeIds: (text) => encodeIds(text),
    }
    cachedUrl = url
    return cached
  })()
  try { return await loading } finally { loading = null; loadingUrl = null }
}

function tokenBytes(tok, byteMap) {
  const bytes = []
  for (const ch of tok) {
    const cp = ch.codePointAt(0)
    const b = byteMap.get(cp)
    if (b !== undefined) bytes.push(b)
  }
  return bytes
}

function tokenText(id) {
  const t = cached
  if (!t) return `#${id}`
  if (t.added.has(id)) return t.added.get(id)
  const tok = t.idToToken[id]
  if (tok == null) return `#${id}`
  const bytes = new Uint8Array(tokenBytes(tok, t.byteMap))
  const text = new TextDecoder('utf-8').decode(bytes)
  const visible = text.replace(/\n/g, '↵').replace(/\t/g, '⇥')
  return visible.trim() || '␣'
}

function decodeIds(ids) {
  const t = cached
  if (!t) return Array.from(ids, id => `#${id}`).join(' ')
  const chunks = []
  let bytes = []
  const flush = () => {
    if (!bytes.length) return
    chunks.push(new TextDecoder('utf-8').decode(new Uint8Array(bytes)))
    bytes = []
  }
  for (const id of ids) {
    if (t.added.has(id)) {
      flush()
      chunks.push(t.added.get(id))
      continue
    }
    const tok = t.idToToken[id]
    if (tok == null) continue
    bytes.push(...tokenBytes(tok, t.byteMap))
  }
  flush()
  return chunks.join('')
}

// The tokenizer.json pretokenizer regex, with JS Unicode property escapes.
const PIECE_RE = /(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu
const SPECIAL_RE = /<\|[^<>]*\|>/g
const encoder = new TextEncoder()

function encodePiece(t, piece) {
  if (!piece) return []
  const ids = []
  for (const m of piece.match(PIECE_RE) || []) {
    const mb = encoder.encode(m)
    let symbols = []
    for (const b of mb) symbols.push(t.byteChar[b])
    while (symbols.length > 1) {
      let bestRank = Infinity, bestIdx = -1
      for (let i = 0; i + 1 < symbols.length; i++) {
        const r = t.ranks.get(symbols[i] + '\u0000' + symbols[i + 1])
        if (r !== undefined && r < bestRank) { bestRank = r; bestIdx = i }
      }
      if (bestIdx < 0) break
      const a = symbols[bestIdx], b = symbols[bestIdx + 1]
      const next = []
      for (let i = 0; i < symbols.length; i++) {
        if (i + 1 < symbols.length && symbols[i] === a && symbols[i + 1] === b) {
          next.push(a + b); i++
        } else next.push(symbols[i])
      }
      symbols = next
    }
    for (const sym of symbols) {
      const id = t.vocab.get(sym)
      if (id !== undefined) ids.push(id)
      else for (const ch of sym) {
        const cid = t.vocab.get(ch)
        if (cid !== undefined) ids.push(cid)
      }
    }
  }
  return ids
}

function encodeIds(text) {
  const t = cached
  if (!t) throw new Error('Tokenizer not loaded')
  const s = String(text ?? '').normalize('NFC')
  const ids = []
  let last = 0
  SPECIAL_RE.lastIndex = 0
  let m
  while ((m = SPECIAL_RE.exec(s))) {
    if (m.index > last) ids.push(...encodePiece(t, s.slice(last, m.index)))
    const sid = t.addedByContent.get(m[0])
    if (sid !== undefined) ids.push(sid)
    else ids.push(...encodePiece(t, m[0]))
    last = SPECIAL_RE.lastIndex
  }
  if (last < s.length) ids.push(...encodePiece(t, s.slice(last)))
  return ids
}

window.CrowdGPTWebGPUTokenizer = { load, tokenText, decodeIds, encodeIds, TOKENIZER_URL, TOKENIZER_URL_V17 }
}
