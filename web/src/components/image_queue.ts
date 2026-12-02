const MAX_IMAGE_REQUESTS = 6;
const IMAGE_REQUEST_TIMEOUT_MS = 30_000;

export function createImageQueue(limit = MAX_IMAGE_REQUESTS, timeoutMs = IMAGE_REQUEST_TIMEOUT_MS) {
  const pending: (() => Promise<void>)[] = [];
  let active = 0;

  function next() {
    if (active >= limit) return;
    const start = pending.shift();
    if (!start) return;
    active++;
    const finish = () => {
      active--;
      next();
    };
    void start().then(finish, finish);
  }

  return (load: (signal: AbortSignal) => Promise<void>) => {
    const controller = new AbortController();
    // Waiting in the queue does not consume the request's timeout.
    const start = () => load(AbortSignal.any([controller.signal, AbortSignal.timeout(timeoutMs)]));
    pending.push(start);
    next();
    return () => {
      const index = pending.indexOf(start);
      if (index >= 0) pending.splice(index, 1);
      else controller.abort();
    };
  };
}
