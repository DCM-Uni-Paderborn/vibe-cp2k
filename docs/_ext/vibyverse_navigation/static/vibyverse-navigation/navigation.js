(() => {
  'use strict';
  const header = document.querySelector('.vv-header');
  const menu = header?.querySelector('.vv-menu-toggle');
  const navigation = header?.querySelector('.vv-navigation');
  const dropdowns = [...(header?.querySelectorAll('.vv-dropdown') || [])];
  if (!menu || !navigation) return;
  document.documentElement.classList.add('vv-nav-ready');
  menu.hidden = false;
  const closeDropdowns = except => dropdowns.forEach(d => { if (d !== except) d.open = false; });
  const close = () => {
    navigation.classList.remove('is-open');
    menu.setAttribute('aria-expanded', 'false');
    closeDropdowns();
  };
  menu.addEventListener('click', () => {
    const open = menu.getAttribute('aria-expanded') !== 'true';
    menu.setAttribute('aria-expanded', String(open));
    navigation.classList.toggle('is-open', open);
    if (open) navigation.querySelector('summary, a')?.focus();
  });
  header.addEventListener('focusout', event => {
    if (event.relatedTarget && !header.contains(event.relatedTarget)) close();
  });
  navigation.addEventListener('keydown', event => {
    if (event.key !== 'Tab' || menu.getAttribute('aria-expanded') !== 'true') return;
    if (event.shiftKey && event.target === navigation.querySelector('summary, a')) {
      event.preventDefault();
      close();
      menu.focus();
    } else if (!event.shiftKey && event.target === navigation.lastElementChild) {
      close();
      menu.focus();
    }
  });
  // Only one dropdown is open at a time.
  dropdowns.forEach(d => d.addEventListener('toggle', () => { if (d.open) closeDropdowns(d); }));
  navigation.addEventListener('click', event => { if (event.target.closest('a')) close(); });
  document.addEventListener('click', event => { if (!header.contains(event.target)) close(); });
  header.addEventListener('click', event => {
    closeDropdowns(dropdowns.find(d => d.contains(event.target)));
  });
  document.addEventListener('keydown', event => {
    if (event.key !== 'Escape') return;
    const open = dropdowns.find(d => d.open);
    if (open) {
      open.open = false;
      open.querySelector('summary').focus();
    } else if (menu.getAttribute('aria-expanded') === 'true') {
      close(); menu.focus();
    }
  });
  window.matchMedia('(max-width:1100px)').addEventListener('change', close);
})();
