(() => {
  const q = id => document.getElementById(id)
  const table = q('stars'), body = table.tBodies[0]
  const rows = Array.from(body.rows)
  const controls = ['query','kind','sel'].map(q)
  const headings = Array.from(table.tHead.rows[0].cells)
  const norm = text => text.toLowerCase().replace(/[\s,]/g,'')
  const terms = rows.map(r => norm(r.textContent + r.dataset.note))
  function filter() {
    const [text, type, sel] = controls.map(el => el.value)
    const word = norm(text).replace(/^(tic|gaia(dr4)?)\s*(?=\d)/, '')
    const query = /^\d+$/.test(word) ? '?q=' + encodeURIComponent(text.trim()) : ''
    const openOrbit = 'selection6.html' + query + '#sources'
    q('openorbit-search').href = openOrbit
    if (sel === '6') {
      q('sel').value = ''
      if (new URLSearchParams(location.search).get('selection') === '6') location.replace(openOrbit)
      else location.assign(openOrbit)
      return
    }
    let n = 0
    rows.forEach((r,i) => {
      const d = r.dataset
      const kinds = [d.cat,...d.tags.split(' ')]
      r.hidden = !(terms[i].includes(word) && (!type || kinds.includes(type)) && (!sel || d.sel === sel))
      if (!r.hidden) n++
    })
    q('total').textContent = n + (n===1 ? ' target' : ' targets')
    q('empty').hidden = n !== 0
  }
  controls.forEach(el => el.addEventListener('input', filter))
  headings.forEach((h,i) => h.querySelector('button').addEventListener('click', () => {
    const asc = h.getAttribute('aria-sort') !== 'ascending'
    headings.forEach(th => th.removeAttribute('aria-sort'))
    h.setAttribute('aria-sort', asc ? 'ascending' : 'descending')
    const val = r => r.cells[i].dataset.value ?? r.cells[i].textContent.trim()
    const cmp = new Intl.Collator('en', {numeric:true})
    const sorted = [...rows].sort((a,b) => {
      const x=val(a), y=val(b)
      const missing = v => v==='' || v==='—'
      if (missing(x) || missing(y)) return Number(missing(x))-Number(missing(y))
      return (asc?1:-1) * ([4,5,6,8].includes(i) ? Number(x)-Number(y) : cmp.compare(x,y))
    })
    body.append(...sorted)
    table.parentNode.scrollTop = 0
  }))
  q('reset').addEventListener('click', () => {
    controls.forEach(el => el.value='')
    headings.forEach(th => th.removeAttribute('aria-sort'))
    body.append(...rows)
    filter()
    table.parentNode.scrollTop = 0
  })
  const params = new URLSearchParams(window.location.search)
  if (params.get('q')) q('query').value = params.get('q')
  for (const [key, id] of [['selection', 'sel'], ['type', 'kind']]) {
    const value = params.get(key)
    if (value && Array.from(q(id).options).some(o => o.value === value)) q(id).value = value
  }
  window.addEventListener('pageshow',filter)
  filter()
})()
