import os

css = """<style>
/* ── Hide Workspace ── */
a#sidebar-workspace-button,
a[href="/workspace"] { display: none !important; }

/* ── Hide Folders ── */
#sidebar-folder-button { display: none !important; }

/* ── Hide Notes ── */
a[href="/notes"] { display: none !important; }

/* ── Hide model selector ── */
button#model-selector-0-button,
button[aria-label^="Selected model"],
button[aria-label="Add Model"] { display: none !important; }

/* ── Hide Set as default ── */
button[aria-label="Set as default"] { display: none !important; }

/* ── Hide Controls (top right) ── */
button[aria-label="Controls"] { display: none !important; }

/* ── Hide Message Action Buttons ── */
button[aria-label="Edit" i] { display: none !important; }

/* ── Hide Temporary chat button (top right circle) ── */
#temporary-chat-button { display: none !important; }

/* ── Hide mic and voice mode ── */
button#voice-input-button,
button[aria-label="Voice Input"],
button[aria-label="Voice mode"] { display: none !important; }

/* ── Hide User menu ── */
button[aria-label="User menu"],
button[aria-label="User Menu"] { display: none !important; }

/* ── Hide Settings ── */
button[aria-label="Open settings"],
button[aria-label="Settings"] { display: none !important; }

/* ── Hide Read Aloud ── */
button[id^="speak-button"],
button[aria-label="Read Aloud"] { display: none !important; }

/* ── Hide Suggested prompts ── */
button.waterfall { display: none !important; }

/* ── Hide Suggested label ── */
div.mb-1.flex.gap-1.text-xs.font-medium { display: none !important; }

/* ── Hide Arena model ── */
button[aria-label*="Arena" i] { display: none !important; }

/* ── Hide the main Attachments '+' button (Targeted via exact ID) ── */
#input-menu-button { display: none !important; }

</style>"""

js = """<script>
(function() {
  const HIDE_ITEMS = [
    'Settings', 'Admin Panel', 'Calendar', 'Automations', 'Playground', 'Releases', 'Keyboard shortcuts',
    'Upload Files', 'Capture', 'Attach Webpage', 'Attach Files', 'Attach Knowledge', 'Reference Chats'
  ];
  const DOCS_URL = 'https://docs.example.com';

  function patchMenu() {
    // Hide the specific dropdown menu items
    document.querySelectorAll('button, a, div[role="menuitem"], button[role="menuitem"], li[role="menuitem"]').forEach(el => {
      const text = el.innerText.trim();

      if (HIDE_ITEMS.includes(text)) {
        const parent = el.parentElement;
        if (parent && parent.className && parent.className.includes('flex items-center')) {
          parent.style.display = 'none';
        } else {
          el.style.display = 'none';
        }
      }

      if (text === 'Documentation' && !el.dataset.patched) {
        el.dataset.patched = 'true';
        el.addEventListener('click', function(e) {
          e.preventDefault();
          e.stopPropagation();
          window.open(DOCS_URL, '_blank');
        });
      }
    });

    // ── NEW SECURITY BLOCK: Disable all hidden file inputs (Kills Shortcuts) ──
    document.querySelectorAll('input[type="file"]').forEach(input => {
        input.disabled = true;
        input.style.display = 'none';
    });
  }

  // ── NEW SECURITY BLOCK: Block Drag-and-Drop file uploads entirely ──
  window.addEventListener('drop', function(e) {
      e.preventDefault();
      e.stopPropagation();
  }, true);
  window.addEventListener('dragover', function(e) {
      e.preventDefault();
      e.stopPropagation();
  }, true);

  const observer = new MutationObserver(patchMenu);
  observer.observe(document.body, { childList: true, subtree: true });
  patchMenu();
})();
</script>"""

build_dir = '/app/build'
patched = 0

for root, dirs, files in os.walk(build_dir):
    for fname in files:
        if fname.endswith('.html'):
            fpath = os.path.join(root, fname)
            with open(fpath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            modified = False
            
            if '</head>' in content and 'Hide Workspace' not in content:
                content = content.replace('</head>', css + '</head>')
                modified = True
                
            if '</body>' in content and 'patchMenu' not in content:
                content = content.replace('</body>', js + '</body>')
                modified = True
                
            if modified:
                with open(fpath, 'w', encoding='utf-8') as f:
                    f.write(content)
                print(f'Patched: {fpath}')
                patched += 1

print(f'Total files patched: {patched}')

for root, dirs, files in os.walk(build_dir):
    for fname in files:
        if fname.endswith('.html'):
            fpath = os.path.join(root, fname)
            with open(fpath, 'r', encoding='utf-8') as f:
                if 'Hide Workspace' in f.read():
                    print(f'Verified OK: {fpath}')