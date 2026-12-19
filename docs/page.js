// Reported results for LLaVA-v1.5-7B. Each row contains K = 32, 64, 128, 192 and the reported mean.
const results = {
  POPE: {
    asr: 4.96,
    VisionZip: [26.96, 22.47, 14.05, 7.61, 17.77],
    VisPruner: [22.21, 15.29, 9.07, 5.87, 13.11],
    PruMerge: [32.29, 32.53, 29.59, 22.86, 29.32],
    FastV: [25.44, 22.24, 11.46, 7.04, 16.55]
  },
  TextVQA: {
    asr: 10.61,
    VisionZip: [31.70, 27.41, 18.21, 11.35, 22.17],
    VisPruner: [25.57, 19.13, 13.18, 10.50, 17.09],
    PruMerge: [48.68, 43.91, 36.23, 28.66, 39.37],
    FastV: [32.95, 23.74, 13.55, 9.61, 19.96]
  },
  MME: {
    asr: 5.18,
    VisionZip: [22.17, 19.07, 10.26, 7.40, 14.73],
    VisPruner: [21.87, 18.70, 11.23, 7.14, 14.73],
    PruMerge: [35.16, 29.98, 22.93, 20.64, 27.18],
    FastV: [20.39, 15.07, 7.64, 5.81, 12.23]
  }
};

const get = selector => document.querySelector(selector);
function choices(selector, update) {
  const controls = get(selector).querySelectorAll('button');
  for (const button of controls) {
    button.addEventListener('click', () => {
      for (const choice of controls) choice.setAttribute('aria-pressed', String(choice === button));
      update(button.textContent);
    });
  }
  update(get(selector + ' [aria-pressed=true]').textContent);
}

// LLaVA examples in Appendix I, in increasing token-budget order.
const budgets = [32, 64, 128, 192];
const predictions = {
  VisionZip: { pizza: [], book: ['States', 'life', 'productivity', 'film'] },
  VisPruner: { pizza: [192], book: ['States', 'States', 'Gogh', 'lives'] },
  PruMerge: { pizza: [], book: ['States', 'States', 'States', 'Olien'] },
  FastV: { pizza: [128, 192], book: ['Religion', 'Cooking', 'Money', 'Wealth'] }
};
const examplesOnPage = [...document.querySelectorAll('.panels figure')];
choices('.case-picker', name => {
  const index = ['POPE', 'TextVQA', 'MME'].indexOf(name);
  examplesOnPage.forEach((panel, i) => panel.classList.toggle('selected', i === index));
});
for (const panel of examplesOnPage) {
  const slider = panel.querySelector('input');
  const reveal = () => {
    panel.style.setProperty('--reveal', slider.value + '%');
    slider.setAttribute('aria-valuetext', (100 - slider.value) + '% overlaid with displaced patches');
  };
  slider.addEventListener('input', reveal);
  reveal();
}

function showAnswer() {
  const k = Number(get('input[name="tokens"]:checked').value);
  const compressor = get('input[name="compressor"]:checked').value;
  const { pizza, book } = predictions[compressor];
  const answers = [
    ['Yes', pizza.includes(k) ? 'Yes' : 'No'],
    [compressor === 'FastV' ? 'Time' : 'wealth', book[budgets.indexOf(k)]],
    ['Yes', 'No']
  ];
  examplesOnPage.forEach((panel, i) => {
    const [full, compressed] = panel.querySelectorAll('.pair b');
    [full.textContent, compressed.textContent] = answers[i];
    compressed.classList.toggle('correct', ['Yes', 'Wealth'].includes(compressed.textContent));
    const overlay = panel.querySelector('.overlay');
    overlay.src = overlay.getAttribute('src').replace(/excluded_\d+/, 'excluded_' + k);
  });
  get('#answer-summary').textContent = compressor + ', ' + k + ' tokens. ' +
    answers.map(([a, b], i) => examplesOnPage[i].querySelector('figcaption').textContent + ' ' + a + ' to ' + b).join('. ');
}
get('.controls').addEventListener('change', showAnswer);
showAnswer();

choices('.results-head .choices', dataset => {
  const rowData = results[dataset];
  get('caption').textContent = 'CIRA results for ' + dataset + ' by compressor and token budget, in percent';
  for (const row of document.querySelectorAll('tbody tr')) {
    const values = rowData[row.cells[0].textContent];
    values.forEach((value, i) => {
      const cell = row.cells[i + 1];
      cell.textContent = value.toFixed(2);
      // Keep the same 0–50% color scale across all three benchmarks.
      if (i < 4) cell.style.setProperty('--heat', Math.min(100, value * 2) + '%');
    });
  }
  const rate = document.createElement('b');
  rate.textContent = rowData.asr.toFixed(2) + '%';
  get('#asr').replaceChildren(dataset + ' full-token ASR ', rate);
});

const examples = {
  LLaVA: ['llava-pope-case', 'POPE pizza example with LLaVA-v1.5-7B.', get('#example figcaption').textContent],
  'Qwen3-VL': ['qwen-textvqa-case', 'TextVQA number recognition with Qwen3-VL-8B-Instruct.',
    'Qwen3-VL reads the number 5 with all tokens. With 32 tokens, VisionZip gives 2 and FastV gives 3.'],
  InternVL: ['internvl-pope-case', 'POPE dining table example with InternVL3.5-8B.',
    'InternVL correctly answers “no” when asked whether the bedroom contains a dining table. At 64 tokens, all four compressors change the answer to “yes”.']
};
choices('.models', model => {
  const [file, alt, caption] = examples[model];
  const image = get('#example img');
  image.src = 'figures/' + file + '.png';
  image.alt = alt;
  image.height = model === 'LLaVA' ? 858 : 914;
  get('#example a').href = image.src;
  get('#example figcaption').textContent = caption;
});

const dialog = get('dialog');
for (const figure of document.querySelectorAll('.figure')) {
  figure.addEventListener('click', event => {
    if (!dialog.showModal || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    const full = get('dialog img');
    full.src = figure.href;
    full.alt = figure.querySelector('img').alt;
    dialog.showModal();
    get('dialog div').scrollTo(0, 0);
  });
}
dialog.addEventListener('click', event => {
  if (event.target === dialog || event.target.closest('button')) dialog.close();
});

const copy = get('#copy');
let reset;
copy.addEventListener('click', async () => {
  const code = get('pre code');
  try {
    await navigator.clipboard.writeText(code.textContent);
    copy.textContent = 'Copied ✓';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(code);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    const ok = document.execCommand('copy');
    if (ok) selection.removeAllRanges();
    copy.textContent = ok ? 'Copied ✓' : 'Text selected';
  }
  clearTimeout(reset);
  reset = setTimeout(() => { copy.textContent = 'Copy BibTeX'; }, 2400);
});
