// Selection 6 is a separate source list. Keep both identifiers as strings.
(() => {
  'use strict'
  if (!window.openOrbitCatalog) return
  const {members, reviews, figureLabels} = window.openOrbitCatalog
  const byId = name => document.getElementById('six-' + name)
  const table = byId('list'), body = table.tBodies[0]
  const headings = Array.from(table.tHead.rows[0].cells)
  const form = byId('filters'), fields = ['query', 'view', 'nss', 'prior', 'tess']
  const params = new URLSearchParams(location.search)
  const perPage = 20, fmt = n => n.toLocaleString('en-US')
  let matches, page = 0, column = -1, ascending = true

  const views = {
    highlights: (r, d) => !!d?.figures,
    assessed: (r, d) => !!d,
    wide: (r, d) => d?.wide === 'reviewed',
    pending: (r, d) => d?.wide === 'follow_up_incomplete',
    controls: (r, d) => d?.code === 'reference',
    hold: (r, d) => d?.code === 'hold',
    catalog: r => !!r[7]
  }
  const wideLabels = {
    reviewed: 'Reviewed without NSS match', reference: 'Reference system',
    follow_up_incomplete: 'Follow-up incomplete', no_data: 'No data',
    no_rise_trigger: 'No brightening trigger'
  }

  function element(tag, text, className) {
    const el = document.createElement(tag)
    el.textContent = text
    if (className) el.className = className
    return el
  }

  function link(href, text) {
    const a = element('a', text)
    a.href = href
    return a
  }

  function detailPanel(row, d) {
    const [id, tic, sample, batch, prior, sectors, missing, illustrated] = row
    const detail = element('div', '', 'six-detail')
    const info = ['Gaia DR4 ' + id, 'Sample · ' + sample, batch ? 'Original batch ' + batch : 'New target']
    if (d) {
      if (d.period) info.push('OpenOrbit period ' + Number(d.period).toFixed(6) + ' d')
      if (d.flags) info.push('OpenOrbit flag value ' + d.flags)
      info.push('Wide search · ' + wideLabels[d.wide])
    }
    detail.append(element('p', info.join('   /   '), 'caption'))
    if (d) {
      const note = element('p', d.reason)
      note.lang = 'en'
      detail.append(note)
    } else {
      detail.append(element('p', sectors
        ? 'Usable TESS photometry. No entry in the individual assessment table.'
        : 'No usable TESS photometry. This source contributes to the target list only.'))
    }
    const actions = element('div', '', 'six-links')
    actions.append(link('selection6.html?gaia=' + id + '#sources', 'Link to source'))
    if (d?.code === 'SLC') actions.append(link('objects/' + tic + '.html', 'Candidate page'))
    if (illustrated) actions.append(link('objects/' + tic + '.html', 'Selection ' + prior + ' plots'))
    if (missing) actions.append(link('_static/selection6/nss_status.csv.gz', 'No-NSS table'))
    for (const ref of d?.figures || []) {
      actions.append(link('_static/selection6/' + ref, figureLabels[ref] + ' (PDF)'))
    }
    detail.append(actions)
    return detail
  }

  function addRow(row) {
    const [id, tic, , , prior, sectors, missing] = row
    const d = reviews[id], tr = body.insertRow(), buttons = []
    const label = d?.label || (sectors ? 'No assessment' : 'No usable data')
    const values = [tic || '—', id, prior ? 'Selection ' + prior : 'New', missing ? 'No match' : 'Matched', sectors, label]
    values.forEach((value, i) => {
      const cell = tr.insertCell()
      cell.dataset.label = headings[i].textContent
      if (i < 2 && value !== '—') {
        const button = element('button', value, 'six-id')
        button.type = 'button'
        button.setAttribute('aria-controls', 'record-' + id)
        button.setAttribute('aria-expanded', 'false')
        button.setAttribute('aria-label', (i ? 'Gaia DR4 ' : 'TIC ') + value + ' details')
        buttons.push(button)
        cell.append(button)
      } else if (i === 5 && d) {
        cell.append(element('span', label, 'badge ' + d.code))
      } else cell.textContent = value
    })
    const extra = body.insertRow()
    extra.id = 'record-' + id
    extra.hidden = true
    extra.className = 'six-expanded'
    const cell = extra.insertCell()
    cell.colSpan = values.length
    function toggle() {
      if (!cell.childElementCount) cell.append(detailPanel(row, d))
      extra.hidden = !extra.hidden
      tr.classList.toggle('selected', !extra.hidden)
      buttons.forEach(b => b.setAttribute('aria-expanded', String(!extra.hidden)))
    }
    buttons.forEach(b => b.addEventListener('click', toggle))
    if (matches.length === 1) toggle()
  }

  function render() {
    const first = page * perPage, end = Math.min(first + perPage, matches.length)
    const total = matches.length
    byId('grid').hidden = !total
    byId('nav').hidden = total <= perPage
    byId('empty').hidden = !!total
    byId('export').disabled = !total
    byId('count').textContent = (total > perPage ? fmt(first + 1) + '–' + fmt(end) + ' of ' : '') +
      fmt(total) + (total === 1 ? ' source' : ' sources')
    byId('page').textContent = 'Page ' + fmt(page + 1) + ' of ' + fmt(Math.ceil(total / perPage))
    byId('prev').disabled = !page
    byId('next').disabled = end >= total
    body.replaceChildren()
    matches.slice(first, end).forEach(addRow)
    byId('grid').scrollTop = 0
  }

  function sortRows() {
    const get = [r => r[1], r => r[0], r => r[4], r => r[6], r => r[5],
      r => reviews[r[0]]?.label || ''][column]
    if (!get) return
    matches.sort((a, b) => {
      const x = get(a), y = get(b)
      if (x === '' || y === '') return Number(x === '') - Number(y === '')
      // Decimal ID order without rounding long Gaia identifiers.
      const order = (column < 2 && x.length - y.length) || (x < y ? -1 : x > y ? 1 : 0)
      return ascending ? order : -order
    })
  }

  function filter(updateURL = true) {
    const [q, view, nss, prior, tess] = fields.map(k => byId(k).value.trim())
    const clean = q.toLowerCase().replace(/[\s,]/g, '')
    const prefix = clean.match(/^(tic|gaia(?:dr4)?)(?=\d)/)?.[1]
    const number = prefix ? clean.slice(prefix.length) : clean
    const exact = !!prefix
    const compare = id => exact ? id === number : id.includes(number)
    matches = members.filter(row => {
      const [id, tic, , , earlier, sectors, missing] = row
      if (number && !((prefix !== 'tic' && compare(id)) ||
                       (!prefix?.startsWith('gaia') && compare(tic)))) return false
      if (view && !views[view](row, reviews[id])) return false
      if (nss && (nss === 'missing') !== !!missing) return false
      if (prior && !(prior === 'new' ? !earlier : prior === 'previous' ? earlier : +prior === earlier)) return false
      return !tess || (tess === 'usable') === !!sectors
    })
    if (number && !prefix) {
      const precise = matches.filter(r => r[0] === number || r[1] === number)
      if (precise.length) matches = precise
    }
    page = 0
    sortRows()
    render()
    if (updateURL && location.protocol !== 'file:') {
      const options = new URLSearchParams()
      fields.forEach(k => {
        if (byId(k).value) options.set(k === 'query' ? 'q' : k, byId(k).value)
      })
      const url = location.pathname + (options.size ? '?' + options : '') + '#sources'
      history.replaceState(null, '', url)
    }
  }

  function exportRows() {
    const quote = cell => '"' + String(cell ?? '').replaceAll('"', '""') + '"'
    const lines = ['source_id,tic_id,sample,previous_selection,catalog_selection,total_sectors,' +
                   'no_nss_solution,illustrated,assessment,review,wide_status,period_days,flag_bits,reason_en']
    for (const r of matches) {
      const d = reviews[r[0]]
      lines.push([...r, d?.code, d?.label, d?.wide, d?.period, d?.flags, d?.reason].map(quote).join(','))
    }
    const url = URL.createObjectURL(new Blob([lines.join('\r\n'), '\r\n'], {type: 'text/csv;charset=utf-8'}))
    const a = link(url, 'CSV')
    a.download = 'selection6-' + matches.length + '.csv'
    a.click()
    setTimeout(() => URL.revokeObjectURL(url), 30000)
  }

  headings.forEach((th, i) => th.querySelector('button').addEventListener('click', () => {
    ascending = column !== i || !ascending
    column = i
    headings.forEach(h => h.removeAttribute('aria-sort'))
    th.setAttribute('aria-sort', ascending ? 'ascending' : 'descending')
    page = 0
    sortRows()
    render()
  }))
  function turn(delta) {
    page += delta
    render()
    byId('count').scrollIntoView({block:'start'})
  }
  byId('prev').addEventListener('click', () => turn(-1))
  byId('next').addEventListener('click', () => turn(1))
  byId('export').addEventListener('click', exportRows)
  form.addEventListener('reset', e => {
    e.preventDefault()
    fields.forEach(k => { byId(k).value = '' })
    headings.forEach(h => h.removeAttribute('aria-sort'))
    column = -1
    filter()
  })
  form.addEventListener('submit', e => { e.preventDefault(); filter() })
  form.addEventListener('input', () => filter())
  for (const key of fields.slice(1)) {
    const field = byId(key), val = params.get(key)
    if (val && Array.from(field.options).some(opt => opt.value === val)) field.value = val
  }
  byId('query').value = params.has('gaia') ? 'Gaia DR4 ' + params.get('gaia') :
    params.has('tic') ? 'TIC ' + params.get('tic') : params.get('q') || ''
  filter(false)
  byId('browser').hidden = false
  byId('fallback').hidden = true
})()
