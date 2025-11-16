const http = require('http');
const fs = require('fs');
const path = require('path');
const { Server } = require('socket.io');

const PORT = process.env.PORT || 3000;

// Creamos un servidor HTTP explícito para poder capturar errores (EADDRINUSE, etc.)
const server = http.createServer();

// Servir archivos estáticos mínimos (index.html y otros archivos en la misma carpeta)
server.on('request', (req, res) => {
  // Normalize path
  let urlPath = req.url;
  if (urlPath === '/') urlPath = '/index.html';

  // Evitar rutas fuera del directorio actual
  const safePath = path.normalize(path.join(__dirname, urlPath));
  if (!safePath.startsWith(__dirname)) {
    res.writeHead(403);
    res.end('Forbidden');
    return;
  }

  fs.stat(safePath, (err, stats) => {
    if (err || !stats.isFile()) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('404 Not Found');
      return;
    }

    const ext = path.extname(safePath).toLowerCase();
    const mime = {
      '.html': 'text/html; charset=utf-8',
      '.js': 'application/javascript; charset=utf-8',
      '.css': 'text/css; charset=utf-8',
      '.json': 'application/json; charset=utf-8',
      '.png': 'image/png',
      '.jpg': 'image/jpeg',
      '.svg': 'image/svg+xml'
    }[ext] || 'application/octet-stream';

    res.writeHead(200, { 'Content-Type': mime });
    const stream = fs.createReadStream(safePath);
    stream.pipe(res);
    stream.on('error', () => {
      res.writeHead(500);
      res.end('Server error');
    });
  });
});

server.on('error', (err) => {
  if (err && err.code === 'EADDRINUSE') {
    console.error(`Error: puerto ${PORT} ya está en uso (EADDRINUSE).`);
    console.error('Cambia el puerto con la variable de entorno PORT o finaliza el proceso que usa ese puerto.');
    process.exit(1);
  }
  console.error('Error en el servidor HTTP:', err);
  process.exit(1);
});

server.listen(PORT, () => {
  console.log(`Servidor HTTP y Socket.IO escuchando en puerto ${PORT}`);
});

const io = new Server(server, {
  cors: { origin: '*' }
});

io.on('connection', socket => {
  console.log('Cliente conectado', socket.id);

  socket.on('mensaje', data => {
    console.log('Mensaje recibido:', data);
    // Responder al cliente con un eco
    socket.emit('mensaje', { recibido: true, eco: data });
  });

  socket.on('disconnect', (reason) => {
    console.log('Cliente desconectado', socket.id, 'razón:', reason);
  });
});
