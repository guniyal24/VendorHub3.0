import { existsSync } from 'node:fs';
import { spawn } from 'node:child_process';

const candidates = [
  process.platform === 'win32' ? '.venv\\Scripts\\python.exe' : '.venv/bin/python',
  'python3',
  'python',
];

const python = candidates.find((candidate) => candidate.includes('/') || candidate.includes('\\')
  ? existsSync(candidate)
  : true);

const child = spawn(python, [
  '-m',
  'uvicorn',
  'backend.main:app',
  '--reload',
  '--host',
  '0.0.0.0',
  '--port',
  process.env.PORT || '8000',
], {
  stdio: 'inherit',
  shell: false,
});

child.on('exit', (code, signal) => {
  if (signal) {
    process.kill(process.pid, signal);
    return;
  }
  process.exit(code ?? 0);
});
