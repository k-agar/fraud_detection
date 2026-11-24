import time
from .config import REDIS_URL

try:
    import redis
    _r = redis.Redis.from_url(REDIS_URL, socket_connect_timeout=0.3, socket_timeout=0.3)
    _r.ping()
except Exception:
    _r = None

_mem: dict = {}
stats = {"hits": 0, "misses": 0}
BACKEND = "redis" if _r else "in-memory"


def get(key):
    v = None
    if _r:
        try: v = _r.get(key)
        except Exception: v = None
    else:
        e = _mem.get(key)
        if e and e[0] > time.time(): v = e[1]
    stats["hits" if v else "misses"] += 1
    return v


def set(key, val, ttl):
    if _r:
        try: _r.setex(key, ttl, val)
        except Exception: pass
    else:
        _mem[key] = (time.time() + ttl, val)
