/*! PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-02995bef0da5a895 */
'use strict'
const $ = (id) => document.getElementById(id)
const paths = {
  grid: 'M4 4h6.5v6.5H4z M13.5 4H20v6.5h-6.5z M4 13.5h6.5V20H4z M13.5 13.5H20V20h-6.5z',
  play: 'M7 5.5l12 6.5-12 6.5z',
  pause: 'M8 5v14M16 5v14',
  stop: 'M5 5h14v14H5z',
  again: 'M4 10a8 8 0 1 1 0 5M4 4v6h6',
  right: 'M9.5 6l6 6-6 6',
  left: 'M14.5 6L8.5 12l6 6',
  camera: 'M3 6h12v12H3z M15 10l6-3v10l-6-3',
  film: 'M3 4h18v16H3z M3 9h18M8 4l3 5M14 4l3 5',
  drinking: 'M12 3.2C9.4 7.6 5.5 11 5.5 14.8a6.5 6.5 0 0 0 13 0c0-3.8-3.9-7.2-6.5-11.6z M9 15.2a3 3 0 0 0 3 2.8',
  eating: 'M3 13h18l-2.4 6.5a1.5 1.5 0 0 1-1.4 1H6.8a1.5 1.5 0 0 1-1.4-1L3 13z M6.5 13a3.5 3.5 0 0 1 3.8-4.2 3.8 3.8 0 0 1 3.4 0A3.5 3.5 0 0 1 17.5 13 M6 16.5h12',
  activity: 'M4 12h4l2.5-6.5 3 13L16 12h4',
  cat: 'M4.5 11.5V4.5l4.8 3.2a9 9 0 0 1 5.4 0l4.8-3.2v7c1.8 4.4-1.3 8.5-7.5 8.5S2.7 15.9 4.5 11.5z M9.2 13h.1 M14.8 13h.1 M10.8 15.8h2.4',
  dog: 'M6.5 8.5L4.5 5c-2.2 2-2.2 6.8 0 8.5l1.5-.8 M17.5 8.5L19.5 5c2.2 2 2.2 6.8 0 8.5l-1.5-.8 M6.2 9.5a6.2 6.2 0 0 1 11.6 0l.4 3.5c0 4.2-2.8 7-6.2 7s-6.2-2.8-6.2-7l.4-3.5z M9.5 12.5h.1 M14.5 12.5h.1 M10.8 15.5c.8.8 1.6.8 2.4 0',
  unknown: 'M4 12a8 8 0 1 0 16 0 8 8 0 1 0-16 0M9 10a3 3 0 1 1 4 2.5L12 14M12 17h.1',
  time: 'M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0M12 7v5l4 2',
}
const pawIcon = (size = 18) =>
  `<svg aria-hidden="true" viewBox="0 0 24 24" width="${size}" height="${size}" fill="currentColor"><ellipse cx="9" cy="6.8" rx="2.1" ry="2.8" transform="rotate(-12 9 6.8)"/><ellipse cx="15" cy="6.8" rx="2.1" ry="2.8" transform="rotate(12 15 6.8)"/><ellipse cx="5.2" cy="11.5" rx="1.9" ry="2.5" transform="rotate(-24 5.2 11.5)"/><ellipse cx="18.8" cy="11.5" rx="1.9" ry="2.5" transform="rotate(24 18.8 11.5)"/><path d="M7.2 17.3c0-2.5 2.2-5 4.8-5s4.8 2.5 4.8 5c0 2.1-1.7 3.2-3.4 2.8-.9-.2-1.9-.2-2.8 0-1.7.4-3.4-.7-3.4-2.8z"/></svg>`
const icon = (key, size = 20) => {
  if (key === 'paw') return pawIcon(size)
  return `<svg aria-hidden="true" viewBox="0 0 24 24" width="${size}" height="${size}" fill="${['play', 'stop'].includes(key) ? 'currentColor' : 'none'}" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="${key === 'pause' ? 3.5 : 2}"><path d="${paths[key] || paths.activity}"/></svg>`
}
const moodGroup = (emotion) => {
  if (emotion === 'relaxed') return 'relaxed'
  if (emotion === 'excited') return 'excited'
  if (['uneasy', 'tense', 'fearful', 'irritated'].includes(emotion)) return 'uneasy'
  if (['attentive', 'curious', 'alert'].includes(emotion)) return 'attentive'
  return ''
}
const moodColor = (emotion) => {
  const g = moodGroup(emotion)
  if (g === 'relaxed') return '#7ce3b5'
  if (g === 'excited') return '#8ec5ff'
  if (g === 'uneasy') return '#ff867e'
  if (g === 'attentive') return '#ffba69'
  return '#a59eb3'
}
const moodFace = (species, emotion, size = 32, bg = '#17151c') => {
  const g = moodGroup(emotion) || 'attentive'
  const color = moodColor(g)
  const isDog = species === 'dog'
  const ears = isDog
    ? `<path d="M8 14L5.5 8c-.8-1.5 1.8-2.6 3.5-1.5l3 2.5M26 14l2.5-6c.8-1.5-1.8-2.6-3.5-1.5l-3 2.5" stroke="${color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" fill="${bg}"/>`
    : `<path d="M8 13L7 6.5l5.5 3.2M26 13l1-6.5-5.5 3.2" stroke="${color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" fill="${bg}"/>`
  let eyes = ''
  let mouth = ''
  if (g === 'relaxed') {
    eyes = `<path d="M11.4 17.5c1-1.3 2.2-1.3 3.2 0M19.4 17.5c1-1.3 2.2-1.3 3.2 0" stroke="${color}" stroke-width="2" stroke-linecap="round"/>`
    mouth = `<path d="M14.8 21c1 1.2 2.2 1.2 2.2 0 0 1.2 1.2 1.2 2.2 0" stroke="${color}" stroke-width="1.7" stroke-linecap="round"/>`
  } else if (g === 'excited') {
    eyes = `<path d="M13.2 14.8v4.2M11.1 16.9h4.2M20.8 14.8v4.2M18.7 16.9h4.2" stroke="${color}" stroke-width="1.9" stroke-linecap="round"/>`
    mouth = `<path d="M14.2 20.5c1.6 2 4 2 5.6 0" stroke="${color}" stroke-width="1.9" stroke-linecap="round"/>`
  } else if (g === 'uneasy') {
    eyes = `<path d="M11.5 16.3l3.2 1.2M22.5 16.3l-3.2 1.2" stroke="${color}" stroke-width="1.9" stroke-linecap="round"/><circle cx="13.2" cy="18.3" r="1.2" fill="${color}"/><circle cx="20.8" cy="18.3" r="1.2" fill="${color}"/>`
    mouth = `<path d="M14.5 22.2c1.2-1 3.8-1 5 0" stroke="${color}" stroke-width="1.8" stroke-linecap="round"/>`
  } else {
    eyes = `<circle cx="13.2" cy="17" r="1.9" fill="${color}"/><circle cx="20.8" cy="17" r="1.9" fill="${color}"/><circle cx="13.8" cy="16.3" r="0.65" fill="${bg}"/><circle cx="21.4" cy="16.3" r="0.65" fill="${bg}"/>`
    mouth = `<path d="M15.8 21.3h2.4" stroke="${color}" stroke-width="1.8" stroke-linecap="round"/>`
  }
  return `<svg aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 34 34" fill="none">${ears}<ellipse cx="17" cy="19" rx="10" ry="8.5" fill="${bg}" stroke="${color}" stroke-width="2"/>${eyes}${mouth}</svg>`
}
const esc = (value) =>
  String(value ?? '').replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
  )
const names = {
  standing: '站立',
  sitting: '坐着',
  lying: '趴卧',
  walking: '行走',
  running: '奔跑',
  eating: '进食',
  drinking: '饮水',
  grooming: '理毛',
  scratching: '抓挠',
  playing: '玩耍',
  jumping: '跳跃',
  sleeping: '睡觉',
  sniffing: '嗅闻',
  hiding: '躲藏',
  unknown: '未确认',
  relaxed: '放松',
  attentive: '关注',
  excited: '兴奋',
  uneasy: '不安',
  curious: '好奇',
  alert: '警觉',
  tense: '紧张',
  fearful: '害怕',
  irritated: '烦躁',
}
const statusNames = {
  active: '进行中',
  interrupted: '已中断',
  completed: '已结束',
  confirming: '变化待确认',
  uncertain: '待确认',
  candidate: '待确认',
}
const speciesNames = { cat: '猫', dog: '狗', unknown: '待识别' }
const label = (value) => names[value] || '未确认'
const pad = (n) => String(n).padStart(2, '0')
const duration = (seconds) =>
  seconds >= 60 ? `${Math.floor(seconds / 60)}分${Math.floor(seconds % 60)}秒` : `${+seconds.toFixed(1)}秒`
const elapsed = (seconds) => `${pad(Math.floor(seconds / 60))}:${pad(Math.floor(seconds % 60))}`
const timeFormatter = new Intl.DateTimeFormat('zh-CN', {
  timeZone: 'Asia/Shanghai',
  hourCycle: 'h23',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
})
const hhmmss = (iso) => timeFormatter.format(new Date(iso))
const api = '/api/device/'
const query = (name, args) => name + '?' + new URLSearchParams(args)
let view = 'live',
  selection = '',
  eventId = '',
  page = 1,
  cardPage = 0,
  epoch = 0,
  renderKey = ''
let selectedDay = '',
  today = '',
  profiles = [],
  current = null,
  health = null,
  feedUrl = '',
  sid = '',
  starting = false
let lastSync = 0,
  lastStatus = 0,
  failed = false,
  ended = false,
  toastTimer,
  videoTimer,
  tickTimer,
  tokenRequest
let pendingId = '',
  sceneMode = false,
  inflight = false,
  displayVersion = 0,
  lastClock = '',
  latest = {}
const connected = () => health && !failed && performance.now() - lastSync < 6000
const profile = (id) => profiles.find((p) => p.pet_id === id)
const anonymous = { name: '身份未确认', pet_id: 'unassigned', species: 'unknown' }
const replace = (el, html) => {
  if (el.innerHTML !== html) el.innerHTML = html
}
function notify(text) {
  $('toast').textContent = text
  $('toast').hidden = false
  clearTimeout(toastTimer)
  toastTimer = setTimeout(() => ($('toast').hidden = true), 2700)
}
async function connect() {
  if (!tokenRequest)
    tokenRequest = fetch('/connect', {
      method: 'POST',
      headers: { 'X-Preview': '1' },
      signal: AbortSignal.timeout(4000),
    })
      .then((r) => {
        if (!r.ok) throw Error('auth')
      })
      .finally(() => (tokenRequest = null))
  return tokenRequest
}
async function request(path, body, retry = true) {
  const res = await fetch(api + path, {
    method: body ? 'POST' : 'GET',
    cache: 'no-store',
    headers: body ? { 'Content-Type': 'application/json' } : {},
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(body ? 24000 : 5500),
  })
  if (res.status === 401 && retry) {
    await connect()
    return request(path, body, false)
  }
  if (!res.ok) {
    const error = Error('request')
    error.status = res.status
    throw error
  }
  return res.json()
}
function photo(p) {
  const sp = p.species === 'dog' ? 'dog' : p.species === 'cat' ? 'cat' : 'unknown'
  return p.portrait
    ? `<img class="portrait ${sp}" src="${api}portrait?id=${p.pet_id}" alt="">`
    : `<span class="portrait ${sp}">${icon(sp === 'unknown' ? 'paw' : sp, 24)}</span>`
}
function card(p, sub, compact = true) {
  const sp = p.species === 'dog' ? 'dog' : p.species === 'cat' ? 'cat' : 'unknown'
  const line = sub
    ? [
        sub.state === 'uncertain'
          ? '行为待确认'
          : sub.behavior === 'unknown'
            ? '观察中'
            : label(sub.behavior),
        ['candidate', 'confirming'].includes(sub.state)
          ? '待确认'
          : sub.emotion !== 'unknown'
            ? label(sub.emotion)
            : '',
      ]
        .filter(Boolean)
        .join(' · ')
    : p.pet_id === 'unassigned'
      ? `今天 ${p.total} 条记录`
      : p.recent
        ? `${p.recent.status === 'completed' ? hhmmss(p.recent.start_at).slice(0, 5) : statusNames[p.recent.status] || '待确认'} · ${label(p.recent.behavior)}`
        : '今天暂无记录'
  const emo = sub ? sub.emotion : p.recent?.emotion
  const badge =
    sp !== 'unknown' && moodGroup(emo)
      ? `<span class="mood-badge">${moodFace(sp, emo, compact ? 32 : 34)}</span>`
      : compact
        ? icon('right', 16)
        : ''
  if (!compact) {
    return `<button class="pet ${sp}" data-go="day" data-id="${p.pet_id}">
      <div class="pet-top">
        ${photo(p)}
        <span class="name"><b>${esc(p.name)}<span class="species-tag">${speciesNames[sp] || ''}</span></b><small>${esc(line)}</small></span>
        ${badge}
      </div>
      <div class="pet-foot">
        <span>${p.pet_id === 'unassigned' ? '待关联档案' : p.recent ? '最近 · ' + label(p.recent.behavior) : '尚无今日活动'}</span>
        <strong>今日 ${p.total || 0} 条</strong>
      </div>
    </button>`
  }
  return `<button class="pet ${sp}${sub ? ' present' : ''}" data-go="day" data-id="${p.pet_id}">${photo(p)}<span class="name"><b>${esc(p.name)}</b><small>${esc(line)}</small></span>${badge}</button>`
}
function setFeed(url) {
  if (url === feedUrl) return
  const feed = $('feed')
  feedUrl = url
  feed.hidden = !url
  $('camera').classList.toggle('has-feed', !!url)
  if (url) feed.src = url
  else feed.removeAttribute('src')
}
function live() {
  if (view !== 'live') return
  const online = connected(),
    replay = health?.source === 'replay',
    running = !!sid,
    s = current
  const finishing = s?.status === 'finishing'
  $('free-scene').checked = sceneMode
  $('free-scene').disabled = starting || !online || finishing
  const delay = performance.now() - lastStatus
  const fresh =
    online &&
    running &&
    s?.status === 'live' &&
    s.session_id === sid &&
    s.result_age_ms != null &&
    !s.stale &&
    s.result_age_ms + delay < s.recognition_ttl_ms
  const visible = fresh
    ? s.subjects.map((p) =>
        s.recognition_age_ms + delay < s.recognition_ttl_ms
          ? p
          : { species: p.species, behavior: 'unknown', emotion: 'unknown' },
      )
    : []
  $('connection').textContent = online ? '已连接' : failed ? '已断开' : '连接中'
  $('connection').parentElement.classList.toggle('ok', online)
  $('dot').className = online ? 'ok' : ''
  replace($('source'), online ? icon(replay ? 'film' : 'camera', 15) + (replay ? '样片' : '实时') : '')
  $('power').disabled = starting || !online || finishing
  $('power').className = running ? 'stop' : ''
  replace(
    $('power'),
    starting
      ? '请稍候'
      : finishing
        ? '收尾中'
        : running
          ? icon('stop', 13) + '停止'
          : icon('play', 14) + (ended ? '再次观察' : '开始观察'),
  )
  let caption = '',
    sub = ''
  if (!online) {
    caption = failed ? '连接已断开' : '正在连接'
    sub = failed ? '正在重试' : ''
  } else if (!running) {
    caption = health.input_failed ? '样片意外中断' : ended ? '本次观察已结束' : '准备观察'
    sub = health.storage ? '' : '存储空间不足'
  } else if (finishing) {
    caption = '样片播放完毕'
    sub = '正在保存记录'
  } else if (s?.status === 'error') {
    caption = '画面不可用'
  } else if (s?.status === 'reconnecting') {
    caption = '画面中断'
    sub = '正在重新连接'
  } else if (!s || s.status === 'connecting') {
    caption = '正在接入画面'
  } else if (sceneMode) {
    caption = s.analysis_status === 'error' ? '场景识别暂不可用' : ''
  } else if (s.analysis_status === 'initializing') {
    caption = '识别中'
  } else if (s.stale || (s.result_age_ms !== null && !fresh)) {
    caption = '等待新画面'
  } else if (!visible.length) {
    caption = '等待宠物出现'
  } else {
    const missing = visible.filter((x) => !x.pet_id).length
    if (missing) {
      caption = `正在观察 ${visible.length} 只宠物`
      sub = missing === visible.length ? '身份未确认' : '部分身份未确认'
    }
  }
  if (!sceneMode && online && running && !finishing && s && !s.model_ready) {
    caption = caption || '观察中'
    sub = '行为分析暂不可用'
  }
  if (s?.recording_error) {
    caption = caption || '观察中'
    sub = '部分录像未能保存'
  }
  replace($('scene'), caption ? caption + (sub ? `<small>${sub}</small>` : '') : '')
  let url = ''
  if (online && !document.hidden) {
    if (running && !finishing && s?.status === 'live') url = api + query('preview', { session_id: sid })
    else if (!running && replay) url = api + 'cover'
  }
  setFeed(url)
  $('camera').classList.toggle('streaming', running)
  if (sceneMode) {
    const text = !online
      ? '正在连接'
      : !running
        ? '点「开始观察」解读眼前的画面'
        : finishing
          ? '观察已结束'
          : s?.analysis_status === 'error'
            ? '请取消后重新勾选'
            : fresh && s.scene_mode && s.scene_text
              ? s.scene_text
              : '正在理解画面…'
    const html = `<div class="description" role="status"><span class="description-icon">${moodFace('cat', 'attentive', 32)}</span><span>${esc(text)}</span></div>`
    replace($('cards'), html)
    renderKey = html
    return
  }
  const rows = visible.map((x) => {
    const p = profile(x.pet_id) || { ...anonymous, species: x.species }
    return [visible.length > 1 && x.track_id ? { ...p, name: `${x.track_id} · ${p.name}` } : p, x]
  })
  if (!rows.length)
    rows.push(
      ...profiles
        .filter((p) => p.pet_id !== 'unassigned')
        .slice(0, 2)
        .map((p) => [p, null]),
    )
  const count = Math.ceil(rows.length / 2)
  if (cardPage >= count) cardPage = 0
  const html =
    rows
      .slice(cardPage * 2, cardPage * 2 + 2)
      .map(([p, s]) => card(p, s, true))
      .join('') +
    (count > 1 ? `<button class="next" data-go="more" aria-label="更多宠物">${icon('right', 18)}</button>` : '')
  if (html !== renderKey) {
    $('cards').innerHTML = html || `<div class="empty-dock">${icon('paw', 18)}<span>暂无宠物档案</span></div>`
    renderKey = html
  }
}
function resetSession(value) {
  displayVersion++
  sid = value || ''
  current = null
  cardPage = 0
  lastStatus = 0
  setFeed('')
}
async function toggle() {
  if (starting || !connected()) return
  starting = true
  live()
  try {
    if (sid) {
      await request('stop', { session_id: sid })
      ended = true
      pendingId = ''
      resetSession('')
    } else {
      pendingId = pendingId || crypto.randomUUID()
      const data = await request('start', { request_id: pendingId, scene_mode: sceneMode })
      pendingId = ''
      ended = false
      resetSession(data.session_id)
    }
  } catch (error) {
    pendingId = error.status ? '' : pendingId
    notify(
      error.status === 507
        ? '存储空间不足'
        : error.status === 409
          ? '正在同步当前会话'
          : '连接中断，正在重试',
    )
  } finally {
    starting = false
    lastSync = 0
    pollSoon()
  }
}
$('free-scene').addEventListener('change', async (ev) => {
  const enabled = ev.target.checked
  if (!sid) {
    sceneMode = enabled
    live()
    return
  }
  starting = true
  displayVersion++
  live()
  try {
    const result = await request('scene', { session_id: sid, enabled })
    sceneMode = result.scene_mode
    current = null
  } catch {
    notify('切换未完成，正在同步')
  } finally {
    starting = false
    lastSync = 0
    pollSoon()
  }
})
async function refreshPets() {
  const data = await request('pets')
  today = data.date
  profiles = data.pets.sort((a, b) => (b.recent?.start_at || '').localeCompare(a.recent?.start_at || ''))
  profiles.push({ ...anonymous, total: data.unassigned_count })
}
async function poll() {
  if (inflight || document.hidden) return
  inflight = true
  try {
    if (!starting && (!sid || !health || failed || performance.now() - lastSync > 3500)) {
      const version = displayVersion
      const result = await request('health')
      if (version !== displayVersion || starting) return
      health = result
      if ((result.session_id || '') !== sid) {
        if (sid && !result.session_id) ended = true
        resetSession(result.session_id)
        pendingId = ''
      }
      await refreshPets()
      lastSync = performance.now()
    }
    if (sid && !starting) {
      const version = displayVersion,
        sent = performance.now()
      let state
      try {
        state = await request(query('status', { session_id: sid }))
      } catch (error) {
        if (error.status !== 404) throw error
        if (version === displayVersion) {
          ended = true
          resetSession('')
          lastSync = 0
        }
        return
      }
      if (version !== displayVersion || state.session_id !== sid || starting) return
      if (current && current.analysis_id !== state.analysis_id) cardPage = 0
      lastStatus = sent
      current = state
      sceneMode = state.scene_mode
    }
    failed = false
    if (view === 'pets') directory()
    if (['day', 'detail'].includes(view) && performance.now() - (latest.at || 0) > 1800) await refreshView()
  } catch (error) {
    failed = true
    current = null
    setFeed('')
    if (view !== 'live' && view !== 'movie') showError()
  } finally {
    inflight = false
    live()
    clearTimeout(tickTimer)
    tickTimer = setTimeout(poll, failed ? 2400 : sid ? 650 : 2000)
  }
}
function pollSoon() {
  clearTimeout(tickTimer)
  if (!inflight) poll()
}

function bar(title, back = 'live', p = null, extra = '', prefix = '') {
  return `<div class="bar">
    <button class="square" aria-label="返回" data-go="${back}">${icon('left', 18)}</button>
    ${p ? photo(p) : ''}<h1 class="clip">${prefix}${esc(title)}</h1>${extra}
    ${back !== 'live' ? `<button class="home" data-go="live">实时</button>` : ''}
  </div>`
}
function panel(html) {
  if (renderKey === html) return
  const open = $('panel').querySelector('details')?.open
  const scroll = $('panel').querySelector('.detail')?.scrollTop || 0
  $('panel').innerHTML = html
  renderKey = html
  if (open && $('panel').querySelector('details')) $('panel').querySelector('details').open = true
  if (scroll && $('panel').querySelector('.detail')) $('panel').querySelector('.detail').scrollTop = scroll
}
function showError() {
  panel(
    bar('暂时无法读取') +
      `<div class="empty">${icon('again', 34)}<button class="primary" data-go="retry">重新加载</button></div>`,
  )
}
function directory() {
  panel(
    bar('宠物档案', 'live', null, '', `<span style="color:var(--amber)">${icon('paw', 18)}</span>`) +
      `<div class="grid">${profiles.map((p) => card(p, null, false)).join('')}</div>`,
  )
}
function stat(p, key) {
  const s = p[key]
  const pct = s.count > 0 ? Math.min(100, Math.max(16, Math.round(s.count * 22 + s.seconds / 25))) : 0
  return `<div class="stat ${key === 'drinking' ? 'water' : ''}">
    <div class="stat-top">
      <span class="stat-label">${icon(key, 19)}<span>${label(key)}</span></span>
      <span class="stat-count">${s.count}<span>次</span></span>
    </div>
    <div class="stat-bar"><div class="stat-fill" style="width:${pct}%"></div></div>
    <small>累计时长 ${duration(s.seconds)}</small>
  </div>`
}
function dayPage(p, data) {
  page = data.page
  const stats =
    selection === 'unassigned' ? '' : `<div class="stats">${stat(p, 'eating')}${stat(p, 'drinking')}</div>`
  const title =
    selectedDay === today
      ? '今天'
      : selectedDay.slice(0, 4) === today.slice(0, 4)
        ? selectedDay.slice(5).replace('-', '月') + '日'
        : selectedDay
  const dateNav = `<div class="date-nav"><button class="square" aria-label="前一天" data-go="yesterday">${icon('left', 15)}</button>
    <span class="date">${title}</span>
    <button class="square" aria-label="后一天" data-go="tomorrow" ${selectedDay >= today ? 'disabled' : ''}>${icon('right', 15)}</button></div>`
  const rows = data.items
    .map((e) => {
      const sym = e.behavior === 'eating' ? 'eating' : e.behavior === 'drinking' ? 'drinking' : 'other'
      const ic = sym === 'other' ? icon('paw', 17) : icon(e.behavior, 18)
      const stateText =
        e.status === 'completed'
          ? e.uncertain_ranges.length
            ? '含待确认'
            : e.playable
              ? '回放'
              : '详情'
          : statusNames[e.status] || '待确认'
      return `<button class="row" data-id="${e.id}" data-go="detail">
        <span class="symbol ${sym}">${ic}</span>
        <span class="when">${hhmmss(e.start_at)}</span><b>${label(e.behavior)}</b>
        <span class="duration">${duration(e.duration_seconds)}</span>
        <span class="row-pill ${sym}">${stateText}</span>
        ${icon(e.playable ? 'play' : 'right', 15)}</button>`
    })
    .join('')
  const nav =
    data.pages < 2
      ? ''
      : `<div class="footer">
    <button class="square" data-go="prev" aria-label="上一页" ${page === 1 ? 'disabled' : ''}>${icon('left', 16)}</button>
    ${page} / ${data.pages}
    <button class="square" data-go="next" aria-label="下一页" ${page === data.pages ? 'disabled' : ''}>${icon('right', 16)}</button>
    </div>`
  panel(
    bar(p.name, 'pets', p, dateNav) +
      stats +
      `<div class="meta"><span>观察记录 · ${data.total} 条</span><span>${p.pending ? `${p.pending} 条尚未结束` : '按时间倒序'}</span></div>
     <div class="list">${rows || `<div class="empty">${icon('paw', 34)}暂无观察记录</div>`}</div>` +
      nav,
  )
}
function detailPage(e) {
  const info =
    e.emotion_detail === 'unknown' ? label(e.emotion) : label(e.emotion) + ' · ' + label(e.emotion_detail)
  const pending = e.clip_status === 'recording' || e.clip_status === 'pending'
  const play = e.playable
    ? e.clip_complete
      ? '播放录像'
      : '播放已有片段'
    : pending
      ? '录像生成中'
      : '重试读取录像'
  const sym = e.behavior === 'eating' ? 'eating' : e.behavior === 'drinking' ? 'drinking' : 'other'
  const headIcon = sym === 'other' ? icon('paw', 20) : icon(e.behavior, 22)
  const emoCol = moodColor(e.emotion)
  const emoPill =
    e.emotion && e.emotion !== 'unknown'
      ? `<span class="emotion-pill" style="color:${emoCol}">${moodFace(e.species, e.emotion, 28)}<span>${label(e.emotion)}</span></span>`
      : ''
  const ranges = e.uncertain_ranges.map((r) => `<p>${hhmmss(r[0])} 至 ${hhmmss(r[1])}</p>`).join('')
  panel(
    bar((e.name || anonymous.name) + ' · ' + hhmmss(e.start_at), 'backday') +
      `<div class="detail">
       <div class="detail-head">
         <span class="symbol ${sym}">${headIcon}</span>
         <div class="detail-main">
           <div><strong>${label(e.behavior)}</strong><span class="dur">${duration(e.duration_seconds)}</span></div>
           <div class="detail-sub">${e.observation_count} 次观察 · ${statusNames[e.status] || '待确认'}</div>
         </div>
         ${emoPill}
       </div>
       <div class="evidence"><h2>行为依据</h2><p>${esc(e.behavior_evidence) || '未见明确动作'}</p>
       <h2 class="mood-heading">状态推测 · ${info}</h2><p>${esc(e.emotion_evidence) || '暂无线索'}</p></div>
       ${ranges ? `<details><summary>含待确认片段（${e.uncertain_ranges.length}）</summary>${ranges}</details>` : ''}
       ${!pending && !e.clip_complete ? `<p class="warning">${e.playable ? '片段不完整' : '录像暂不可用'}</p>` : ''}
     </div><div class="detail-footer">
       <button class="primary" data-go="${e.playable ? 'movie' : 'retry'}" ${pending ? 'disabled' : ''}>${icon(e.playable ? 'play' : pending ? 'time' : 'again', 17)}${play}</button>
     </div>`,
  )
}
async function refreshView() {
  const token = epoch
  try {
    if (view === 'day') {
      const result = await Promise.all([
        request(query('pets', { date: selectedDay })),
        request(query('events', { pet_id: selection, date: selectedDay, page, limit: 3 })),
      ])
      if (token !== epoch) return
      const p = selection === 'unassigned' ? anonymous : result[0].pets.find((p) => p.pet_id === selection)
      if (!p) throw Error()
      dayPage(p, result[1])
    } else if (view === 'detail') {
      const e = await request(query('event', { id: eventId }))
      if (token !== epoch) return
      if (e.pet_id !== selection) {
        selection = e.pet_id
        page = 1
      }
      latest.event = e
      detailPage(e)
    }
    latest.at = performance.now()
  } catch (error) {
    if (token === epoch) showError()
  }
}
function movie(e) {
  const token = epoch
  panel(
    bar('回放 · ' + (e.name || anonymous.name) + ' · ' + hhmmss(e.start_at), 'detail') +
      `<video id="movie" playsinline muted preload="auto"></video>
    <div class="controls"><button class="square" id="toggle" data-go="pause" aria-label="暂停">${icon('pause', 18)}</button>
      <input type="range" id="seek" min="0" max="1" step=".05" value="0" aria-label="播放进度">
      <output id="position">00:00 / --:--</output>
      <button class="square" data-go="again" aria-label="重新播放">${icon('again', 18)}</button>
    </div>`,
  )
  const v = $('movie')
  function error() {
    if (token !== epoch) return
    clearTimeout(videoTimer)
    v.onerror = null
    v.pause()
    panel(
      bar('录像加载失败', 'detail') +
        '<div class="empty">录像暂不可用<button class="primary" data-go="movie">重新播放</button></div>',
    )
  }
  function track() {
    if (token !== epoch || !isFinite(v.duration)) return
    $('seek').max = v.duration
    $('seek').value = v.currentTime
    $('position').textContent = elapsed(v.currentTime) + ' / ' + elapsed(v.duration)
  }
  function redraw() {
    if (token !== epoch || !$('toggle')) return
    $('toggle').innerHTML = icon(v.paused ? 'play' : 'pause', 18)
    $('toggle').setAttribute('aria-label', v.paused ? '播放' : '暂停')
  }
  videoTimer = setTimeout(error, 20000)
  v.onloadeddata = () => {
    clearTimeout(videoTimer)
    track()
  }
  v.onplaying = () => {
    clearTimeout(videoTimer)
    redraw()
  }
  v.onwaiting = () => {
    clearTimeout(videoTimer)
    videoTimer = setTimeout(error, 18000)
  }
  v.onpause = redraw
  v.ontimeupdate = track
  v.onerror = error
  $('seek').oninput = (ev) => (v.currentTime = Number(ev.target.value))
  v.src = api + query('media', { id: e.id })
  v.play().catch(redraw)
}
function go(next, id) {
  const token = ++epoch
  clearTimeout(videoTimer)
  if ($('movie')) {
    $('movie').onerror = null
    $('movie').pause()
    $('movie').removeAttribute('src')
    $('movie').load()
  }
  view = next
  renderKey = ''
  $('live').hidden = next !== 'live'
  $('panel').hidden = next === 'live'
  $('panel').replaceChildren()
  if (next === 'live') {
    live()
    pollSoon()
    return
  }
  setFeed('')
  if (next === 'pets') {
    directory()
    return
  }
  if (next === 'movie') {
    movie(latest.event)
    return
  }
  if (next === 'day' && id) {
    selection = id
    page = 1
    selectedDay = today
  }
  if (next === 'detail' && id) eventId = id
  panel(bar('正在读取…') + '<div class="empty">加载中</div>')
  latest.at = performance.now()
  if (epoch === token) refreshView()
}
$('device').addEventListener('click', (ev) => {
  const target = ev.target.closest('button[data-go]')
  if (!target || target.disabled) return
  const { go: action, id } = target.dataset
  if (action === 'toggle') return toggle()
  if (action === 'more') {
    cardPage++
    live()
    return
  }
  if (action === 'yesterday' || action === 'tomorrow') {
    const day = new Date(selectedDay + 'T00:00:00Z')
    day.setUTCDate(day.getUTCDate() + (action === 'yesterday' ? -1 : 1))
    selectedDay = day.toISOString().slice(0, 10)
    page = 1
    return go('day')
  }
  if (action === 'prev' || action === 'next') {
    page += action === 'next' ? 1 : -1
    return go('day')
  }
  if (action === 'backday') return go('day')
  if (action === 'retry') {
    pollSoon()
    return go(view)
  }
  if (action === 'again' || action === 'pause') {
    const v = $('movie')
    if (action === 'again') v.currentTime = 0
    if (action === 'again' || v.paused) v.play().catch(() => notify('播放失败，请重试'))
    else v.pause()
    return
  }
  go(action, id)
})
function resize() {
  const ratio = Math.min(1, innerWidth / 640, innerHeight / 480)
  $('device').style.transform = `scale(${ratio})`
}
function updateClock() {
  const value = hhmmss(Date.now()).slice(0, 5)
  if (value !== lastClock) {
    $('clock').textContent = value
    lastClock = value
  }
}
$('feed').onerror = () => {
  feedUrl = ''
  $('feed').hidden = true
  $('camera').classList.remove('has-feed')
}
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    setFeed('')
    current = null
    clearTimeout(tickTimer)
  } else {
    lastSync = 0
    pollSoon()
  }
})
window.addEventListener('resize', resize)
resize()
updateClock()
document.querySelector('[data-icon=paw]').innerHTML = icon('paw', 15)
setInterval(() => {
  updateClock()
  if (!document.hidden) live()
}, 350)
connect()
  .catch(() => {
    failed = true
  })
  .finally(poll)
