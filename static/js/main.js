/* ============================================================
   AI Travel Planner — Main JavaScript
   Shared: dark mode, toasts, markdown, scroll, particles
   Chat-specific logic lives in templates/chat.html
   ============================================================ */

// ─────────────────────────────────────────────────────────────────────────────
// DARK MODE  (runs before DOMContentLoaded to avoid flash)
// ─────────────────────────────────────────────────────────────────────────────
(function initTheme() {
  const saved = localStorage.getItem('travelai-theme') || 'light';
  document.documentElement.setAttribute('data-bs-theme', saved);
  updateThemeUI(saved);
})();

function updateThemeUI(theme) {
  const icon = document.getElementById('themeIcon');
  if (icon) icon.className = theme === 'dark' ? 'bi bi-sun-fill' : 'bi bi-moon-stars';
}

document.addEventListener('DOMContentLoaded', () => {
  const btn = document.getElementById('themeToggle');
  if (btn) {
    btn.addEventListener('click', () => {
      const html = document.documentElement;
      const next = html.getAttribute('data-bs-theme') === 'dark' ? 'light' : 'dark';
      html.setAttribute('data-bs-theme', next);
      localStorage.setItem('travelai-theme', next);
      updateThemeUI(next);
    });
  }
  updateThemeUI(document.documentElement.getAttribute('data-bs-theme') || 'light');
});

// ─────────────────────────────────────────────────────────────────────────────
// NAVBAR — scroll shadow
// ─────────────────────────────────────────────────────────────────────────────
window.addEventListener('scroll', () => {
  document.getElementById('mainNavbar')
    ?.classList.toggle('scrolled', window.scrollY > 30);
  document.getElementById('scrollTopBtn')
    ?.classList.toggle('show', window.scrollY > 400);
}, { passive: true });

document.getElementById('scrollTopBtn')?.addEventListener('click', () => {
  window.scrollTo({ top: 0, behavior: 'smooth' });
});

// ─────────────────────────────────────────────────────────────────────────────
// TOAST NOTIFICATIONS
// ─────────────────────────────────────────────────────────────────────────────
function showToast(message, type = 'info', duration = 3500) {
  let container = document.getElementById('toastContainer');
  if (!container) {
    container = document.createElement('div');
    container.id = 'toastContainer';
    container.className = 'toast-container-custom';
    document.body.appendChild(container);
  }
  const icons = { success: '✅', danger: '❌', warning: '⚠️', info: 'ℹ️' };
  const toast = document.createElement('div');
  toast.className = `custom-toast ${type}`;
  toast.innerHTML = `<span>${icons[type] || 'ℹ️'}</span><span>${message}</span>`;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateX(20px)';
    toast.style.transition = 'opacity .3s, transform .3s';
    setTimeout(() => toast.remove(), 350);
  }, duration);
}

// ─────────────────────────────────────────────────────────────────────────────
// MARKDOWN → HTML  (shared by chat + itinerary)
// Handles: headings, bold/italic, tables, lists, code, hr, line-breaks
// ─────────────────────────────────────────────────────────────────────────────
function renderMarkdown(text) {
  if (!text) return '';

  // Escape HTML first
  let html = text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');

  // Headings
  html = html.replace(/^#{4}\s+(.+)$/gm, '<h5 class="md-h5">$1</h5>');
  html = html.replace(/^#{3}\s+(.+)$/gm, '<h4 class="md-h4">$1</h4>');
  html = html.replace(/^#{2}\s+(.+)$/gm, '<h3 class="md-h3">$1</h3>');
  html = html.replace(/^#\s+(.+)$/gm,    '<h2 class="md-h2">$1</h2>');

  // Bold & italic
  html = html.replace(/\*\*\*(.+?)\*\*\*/gs, '<strong><em>$1</em></strong>');
  html = html.replace(/\*\*(.+?)\*\*/gs,     '<strong>$1</strong>');
  html = html.replace(/\*(.+?)\*/gs,         '<em>$1</em>');

  // Inline code
  html = html.replace(/`([^`\n]+)`/g, '<code>$1</code>');

  // Tables — handle | … | rows
  html = html.replace(
    /(\|.+\|\n)((?:\|[-:| ]+\|\n))((?:\|.+\|\n?)+)/g,
    (_, head, _sep, body) => {
      const parseCols = row => row.trim().split('|').slice(1, -1).map(c => c.trim());
      const hCols = parseCols(head);
      const bRows = body.trim().split('\n').map(parseCols);
      const th = hCols.map(c => `<th>${c}</th>`).join('');
      const tb = bRows.map(row =>
        `<tr>${row.map(c => `<td>${c}</td>`).join('')}</tr>`
      ).join('');
      return `<div class="table-responsive my-2"><table class="table table-sm table-bordered"><thead class="table-light"><tr>${th}</tr></thead><tbody>${tb}</tbody></table></div>`;
    }
  );

  // Unordered list blocks (lines starting with -, *, bullet emojis)
  html = html.replace(
    /((?:^[ \t]*[-*•✅✔️🔹🔸▶️➡️🌟💡⚠️ℹ️🛡️📌🗺️🏨✈️🚌🚗🏖️🏔️🛕🐘🍜🛍️🧘🌱🎒]\s+.+\n?)+)/gm,
    block => {
      const items = block.trim().split('\n').map(line =>
        `<li>${line.replace(/^[ \t]*[-*•✅✔️🔹🔸▶️➡️🌟💡⚠️ℹ️🛡️📌🗺️🏨✈️🚌🚗🏖️🏔️🛕🐘🍜🛍️🧘🌱🎒]\s+/, '')}</li>`
      ).join('');
      return `<ul class="md-ul">${items}</ul>`;
    }
  );

  // Ordered list blocks
  html = html.replace(
    /((?:^[ \t]*\d+\.\s+.+\n?)+)/gm,
    block => {
      const items = block.trim().split('\n').map(line =>
        `<li>${line.replace(/^[ \t]*\d+\.\s+/, '')}</li>`
      ).join('');
      return `<ol class="md-ol">${items}</ol>`;
    }
  );

  // Horizontal rule
  html = html.replace(/^---+$/gm, '<hr class="md-hr" />');

  // Day headers — "Day 1:", "Day 1 —", "**Day 1**" patterns
  html = html.replace(
    /(?:^|\n)((?:&lt;strong&gt;)?Day\s+\d+[:\s—–-].*?)(?=\n|$)/gi,
    (m, day) => `\n<div class="day-section-header">${day}</div>`
  );

  // Paragraphs (blank lines → paragraph breaks)
  html = html.replace(/\n{2,}/g, '</p><p class="md-p">');

  // Line breaks
  html = html.replace(/\n/g, '<br />');

  return `<p class="md-p">${html}</p>`;
}

// ─────────────────────────────────────────────────────────────────────────────
// CHAT UTILITIES  (used by chat.html)
// ─────────────────────────────────────────────────────────────────────────────

// Shared loading flag — prevents double-sends
let isChatLoading = false;

function scrollToBottom() {
  const container = document.getElementById('chatMessages');
  if (container) {
    // Smooth only if near bottom, instant otherwise for long AI messages
    const nearBottom = container.scrollHeight - container.scrollTop - container.clientHeight < 300;
    container.scrollTo({ top: container.scrollHeight, behavior: nearBottom ? 'smooth' : 'auto' });
  }
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 200) + 'px';
}

function handleChatKey(event) {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    if (typeof sendMessage === 'function') sendMessage();
  }
}

function escapeHtml(text) {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/\n/g, '<br>');
}

// sendQuickPrompt & insertPrompt — used from inline onclick in chat sidebar
function sendQuickPrompt(prompt) {
  const input = document.getElementById('chatInput');
  if (input) {
    input.value = prompt;
    if (typeof sendMessage === 'function') sendMessage();
  }
}

function insertPrompt(prompt) {
  const input = document.getElementById('chatInput');
  if (input) {
    input.value = prompt;
    autoResize(input);
    if (typeof updateCharCounter === 'function') updateCharCounter(prompt.length);
    input.focus();
  }
}

// toggleSidebar — mobile chat sidebar
function toggleSidebar() {
  const sidebar = document.getElementById('chatSidebar');
  const overlay = document.getElementById('sidebarOverlay');
  if (!sidebar || !overlay) return;
  sidebar.classList.toggle('mobile-open');
  overlay.classList.toggle('active');
}

// ─────────────────────────────────────────────────────────────────────────────
// HERO PARTICLES
// ─────────────────────────────────────────────────────────────────────────────
(function initParticles() {
  const container = document.getElementById('particles');
  if (!container) return;

  const emojis = ['✈️','🌍','🗺️','🏖️','🏔️','🗼','⛩️','🏝️','🌴','🛕','🧳','🌸'];
  for (let i = 0; i < 14; i++) {
    const el      = document.createElement('div');
    const size    = Math.random() * 22 + 12;
    const left    = Math.random() * 100;
    const delay   = Math.random() * 8;
    const dur     = Math.random() * 10 + 14;
    const opacity = Math.random() * 0.18 + 0.05;
    el.textContent = emojis[i % emojis.length];
    el.style.cssText = `
      position:absolute;font-size:${size}px;left:${left}%;
      top:${Math.random() * 100}%;opacity:${opacity};
      animation:floatParticle ${dur}s ${delay}s infinite ease-in-out alternate;
      pointer-events:none;user-select:none;`;
    container.appendChild(el);
  }

  if (!document.getElementById('particle-style')) {
    const s = document.createElement('style');
    s.id = 'particle-style';
    s.textContent = `@keyframes floatParticle {
      from { transform: translateY(0) rotate(0deg); }
      to   { transform: translateY(-32px) rotate(12deg); }
    }`;
    document.head.appendChild(s);
  }
})();

// ─────────────────────────────────────────────────────────────────────────────
// INTERSECTION OBSERVER — fade-in on scroll
// ─────────────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  const style = document.createElement('style');
  style.textContent = '.scroll-reveal { opacity:0; transform:translateY(20px); transition: opacity .55s ease, transform .55s ease; } .scroll-reveal.visible { opacity:1 !important; transform:translateY(0) !important; }';
  document.head.appendChild(style);

  const observer = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting) { e.target.classList.add('visible'); observer.unobserve(e.target); }
    });
  }, { threshold: 0.1 });

  document.querySelectorAll(
    '.feature-card, .dest-card, .step-card, .style-card, .kpi-card, .trip-card, .inspo-card'
  ).forEach(el => {
    el.classList.add('scroll-reveal');
    observer.observe(el);
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// UTILITY
// ─────────────────────────────────────────────────────────────────────────────
function debounce(fn, wait = 300) {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), wait); };
}
