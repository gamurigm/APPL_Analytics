npm installconst { io } = require('socket.io-client');

// Forzamos websocket para descartar problemas con polling y obtener errores más claros.
// También limitamos reintentos para pruebas rápidas.
const socket = io('http://localhost:3000', {
  transports: ['websocket'],
  reconnectionAttempts: 5,
  timeout: 5000
});

socket.on('connect', () => {
  console.log('Conectado al servidor, id=', socket.id);
  socket.emit('mensaje', { texto: 'Hola desde client.js', hora: new Date().toISOString() });
});

socket.on('connect_error', (err) => {
  console.error('Error conexión (connect_error):', err && err.message ? err.message : err);
});

socket.on('error', (err) => {
  console.error('Error general (error):', err);
});

socket.on('disconnect', (reason) => {
  console.log('Desconectado: ', reason);
});

socket.on('reconnect_attempt', (n) => {
  console.log('Intentando reconectar... intento #', n);
});

socket.on('mensaje', (data) => {
  console.log('Mensaje desde servidor (eco):', data);
});
