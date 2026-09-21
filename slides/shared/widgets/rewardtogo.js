// The last five steps of an illustrative CartPole episode. Show the suffix
// that remains in R_t as the presenter selects earlier or later actions.
import { h, isPrint } from './util.js';

export function mount(el) {
  el.classList.add('widget');
  const pushes = ['←', '→', '→', '←', '→'];
  const row = h('div', { style: 'display:grid; grid-template-columns:repeat(5, 1fr); gap:8px; text-align:center' });
  const result = h('output', { style: 'display:block; text-align:center; font-size:1.24em; margin-top:28px' });
  const steps = pushes.map((direction, i) => {
    const action = h(isPrint() ? 'span' : 'button', {
      style: 'display:inline-block; min-width:125px; font-size:1.05em',
      onclick: () => select(i),
    }, 'Push ' + (i + 1) + '  ' + direction);
    const reward = h('div', { class: 'reward', style: 'margin-top:24px; padding:16px; border-top:4px solid; font:1.35em var(--mono)' }, '+1');
    row.append(h('div', {}, action, reward));
    return { action, reward };
  });

  function select(index) {
    for (const [i, { action, reward }] of steps.entries()) {
      action.classList.toggle('active', i === index);
      action.style.color = i === index ? 'var(--accent)' : 'var(--fg)';
      action.setAttribute('aria-pressed', String(i === index));
      reward.style.color = i < index ? 'var(--fg-dim)' : 'var(--green)';
      reward.style.background = i < index ? 'transparent' : 'var(--bg-2)';
      reward.style.textDecoration = i < index ? 'line-through' : 'none';
    }
    result.replaceChildren('Reward-to-go for push ' + (index + 1) + ' = ',
      h('span', { class: 'green' }, String(steps.length - index)));
  }
  el.append(row, result);
  select(2);
}
