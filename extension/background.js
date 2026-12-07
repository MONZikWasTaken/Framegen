'use strict';

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message?.type !== 'fcOpenOptions') return undefined;

  const createOptions = {
    url: chrome.runtime.getURL('options.html'),
    active: true,
  };
  if (Number.isInteger(sender.tab?.windowId)) createOptions.windowId = sender.tab.windowId;
  if (Number.isInteger(sender.tab?.index)) createOptions.index = sender.tab.index + 1;

  chrome.tabs.create(createOptions)
    .then(tab => sendResponse({ ok: true, tabId: tab.id }))
    .catch(error => sendResponse({
      ok: false,
      error: error instanceof Error ? error.message : String(error),
    }));
  return true;
});

// The options page stores every setting, so a new default alone would not reach anyone who ever saved there.
chrome.runtime.onInstalled.addListener(({ reason, previousVersion }) => {
  if (reason === 'update' && olderThan(previousVersion, [2, 3, 2])) chrome.storage.local.set({ cadenceSmoothing: false });
});

function olderThan(version, than) {
  const parts = String(version).split('.').map(Number);
  for (let i = 0; i < than.length; i++) {
    const d = (parts[i] || 0) - than[i];
    if (d) return d < 0;
  }
  return false;
}
