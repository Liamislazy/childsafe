// Shows ChildSafe alerts pushed by the server; no images are ever sent.
// It answers back: "seen" once the notification is on screen, "ack" when the caregiver taps the button.
const report = (path, id) => fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({id})}).then(r => { if (!r.ok) throw Error(r.status); });

function show(data) {
  const danger = (data.level || 0) >= 2, quiet = data.kind === 'answered' || (data.kind === 'watch' && !data.level);
  return self.registration.showNotification(data.title || 'ChildSafe', {
    body: data.body || '',
    // The laptop going silent is its own notification: it must not replace an alert nobody read yet.
    tag: data.kind === 'watch' || data.kind === 'welcome' ? 'childsafe-' + data.kind : danger ? 'childsafe-danger' : 'childsafe-caution',
    renotify: !quiet,
    silent: quiet,
    // Both stay until tapped: a caregiver who is away must still see a yellow alert later.
    requireInteraction: !quiet,
    // Red: long pattern. Yellow: three short buzzes, clearly different. Browsers choose the sound.
    ...(quiet ? {} : {vibrate: danger ? [400, 150, 400, 150, 800] : [200, 120, 200, 120, 200]}),
    data,
    actions: data.id && data.kind !== 'welcome' ? [{action: 'ack', title: 'Tôi đang tới'}] : [],
  });
}

const pages = () => clients.matchAll({type: 'window', includeUncontrolled: true});
const refresh = (what = 'refresh') => pages().then(list => list.forEach(page => page.postMessage(what)));

self.addEventListener('push', event => {
  const data = event.data ? event.data.json() : {};
  // "seen" goes after the notification is up, so its time is when the caregiver could see it.
  event.waitUntil(show(data).then(() => Promise.allSettled([data.id && report('/api/seen', data.id), refresh(data.kind === 'welcome' ? 'welcome' : 'refresh')])));
});

self.addEventListener('notificationclick', event => {
  const data = event.notification.data || {};
  event.notification.close();
  if (event.action === 'ack') {
    // Losing the answer silently would leave the caregiver believing it arrived: show the alert again.
    event.waitUntil(report('/api/ack', data.id).then(() => refresh(), error => error.message === '404'
      ? show({kind: 'answered', title: 'ChildSafe: cảnh báo đã cũ', body: 'Máy chủ không còn giữ cảnh báo này. Hãy tới xem bé.'})
      : show({...data, body: 'Chưa gửi được câu trả lời, hãy bấm lại. ' + (data.body || '').replace(/^Chưa gửi.*?lại\. /, '')})));
    return;
  }
  event.waitUntil(pages().then(list => list.length ? list[0].focus() : clients.openWindow('/')));
});
