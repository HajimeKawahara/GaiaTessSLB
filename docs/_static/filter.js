// Render one page at a time. Keep the original rows available without JavaScript.
(() => {
  const get = id => document.getElementById(id)
  const table = get('stars'), body = table.tBodies[0]
  const headings = Array.from(table.tHead.rows[0].cells)
  const controls = ['query','kind','sel'].map(get)
  const normalize = s => s.toLowerCase().replace(/[\s,]/g,'')
  const original = Array.from(body.rows).map(row => ({
    row, id: row.cells[1].textContent, tic: row.cells[0].textContent,
    types: [row.dataset.cat, ...row.dataset.tags.split(' ')],
    selections: row.dataset.sel.split(' '),
    terms: normalize(row.textContent + row.dataset.note),
    values: Array.from(row.cells, c => c.dataset.value ?? c.textContent.trim())
  }))
  const data = window.openOrbitCatalog
  const records = original.filter(r => ['SLB','SLC'].includes(r.types[0]))
  const byId = new Map(original.map(r => [r.id,r]))
  const added = new Set(records.map(r => r.id))
  const remaining = []
  if (data) {
    for (const [id,tic,,,,sectors] of data.members) {
      if (added.has(id)) continue
      const review = data.reviews[id]
      const label = review?.label || (sectors ? 'Unassessed' : 'No usable data')
      const type = review?.code === 'hold' ? 'Hold' : 'OpenOrbit'
      const period = review?.period ? Number(review.period).toFixed(6) : ''
      const row = byId.get(id) || {id,tic,types:[type],selections:['6'],
        terms:normalize([tic,id,label,period,'OpenOrbit'].join('/')),
        values:[tic,id,label,'6',period,'','','','']}
      if (review?.figures) {
        records.push(row)
        added.add(id)
      } else if (!byId.has(id)) remaining.push(row)
    }
  }
  records.push(...original.filter(r => !added.has(r.id)))
  for (const row of remaining) records.push(row)
  const limit = 100
  const fmt = n => n.toLocaleString('en-US')
  const compare = new Intl.Collator('en',{numeric:true})
  let page = 0, order = -1, ascending = true, results = []

  function renderRow(item) {
    if (item.row) return item.row
    const row = document.createElement('tr')
    row.dataset.sel = '6'
    row.dataset.cat = item.types[0]
    item.values.forEach((value,i) => {
      const cell = row.insertCell()
      if (i === 0 || i === 1 || i === 3) {
        const a = document.createElement('a')
        a.href = i === 3 ? 'selection6.html' : 'selection6.html?gaia=' + item.id + '#sources'
        a.textContent = value || '—'
        if (!i) a.className = 'tic'
        if (i === 1) cell.className = 'gaia'
        cell.append(a)
      } else if (i === 2) {
        const tag = document.createElement('span')
        tag.className = 'badge ' + item.types[0]
        tag.textContent = value
        cell.append(tag)
      } else cell.textContent = value || '—'
    })
    return row
  }
  function render() {
    const start = page * limit, total = results.length
    body.replaceChildren(...results.slice(start,start+limit).map(renderRow))
    table.parentNode.scrollTop = 0
    get('total').textContent = fmt(total) + (total === 1 ? ' target' : ' targets')
    get('empty').hidden = !!total
    get('catalog-nav').hidden = total <= limit
    get('catalog-prev').disabled = !page
    get('catalog-next').disabled = start + limit >= total
    get('catalog-range').textContent = fmt(start+1) + '–' + fmt(Math.min(start+limit,total)) + ' of ' + fmt(total)
  }
  function filter() {
    const [query,type,sel] = controls.map(el => el.value)
    const term = normalize(query)
    const match = term.match(/^(tic|gaia(?:dr4)?)?(\d+)$/)
    results = records.filter(r => {
      if ((type && !r.types.includes(type)) || (sel && !r.selections.includes(sel))) return false
      if (!match) return r.terms.includes(term)
      return (match[1] !== 'tic' && r.id.includes(match[2])) ||
        (!match[1]?.startsWith('gaia') && r.tic.includes(match[2]))
    })
    if (match) {
      const exact = results.filter(r => r.id === match[2] || r.tic === match[2])
      if (exact.length) results = exact
    }
    if (order >= 0) results.sort((a,b) => {
      const x=a.values[order], y=b.values[order]
      const missing = v => v === '' || v === '—'
      if (missing(x) || missing(y)) return Number(missing(x))-Number(missing(y))
      const diff = [4,5,6,8].includes(order) ? Number(x)-Number(y) : compare.compare(x,y)
      return ascending ? diff : -diff
    })
    page = 0
    render()
  }
  controls.forEach(el => el.addEventListener('input', filter))
  headings.forEach((h,i) => h.querySelector('button').addEventListener('click', () => {
    ascending = order !== i || !ascending
    order = i
    headings.forEach(th => th.removeAttribute('aria-sort'))
    h.setAttribute('aria-sort',ascending ? 'ascending' : 'descending')
    filter()
  }))
  get('reset').addEventListener('click', () => {
    controls.forEach(el => el.value = '')
    headings.forEach(th => th.removeAttribute('aria-sort'))
    order = -1
    filter()
  })
  for (const [id,step] of [['catalog-prev',-1],['catalog-next',1]]) {
    get(id).addEventListener('click', () => {
      page += step
      render()
      table.parentNode.scrollIntoView({block:'start'})
    })
  }
  const params = new URLSearchParams(location.search)
  get('query').value = params.get('q') || params.get('tic') || params.get('gaia') || ''
  for (const [key,id] of [['selection','sel'],['type','kind']]) {
    const val = params.get(key)
    if (val && Array.from(get(id).options).some(o => o.value === val)) get(id).value = val
  }
  filter()
})()
