// Service worker minimal : l'app reste 100 % en ligne (voix et IA), rien n'est mis en cache.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', () => {});
