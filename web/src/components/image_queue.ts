const MAX_IMAGE_REQUESTS = 6;

export function createImageQueue(limit = MAX_IMAGE_REQUESTS) {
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

  return (start: () => Promise<void>) => {
    pending.push(start);
    next();
    return () => {
      const index = pending.indexOf(start);
      if (index >= 0) pending.splice(index, 1);
    };
  };
}
