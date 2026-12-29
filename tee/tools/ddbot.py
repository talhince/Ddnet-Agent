"""Faz 12: ajanı bir DDNet sunucusunda (yerel veya uzak) oynatır.

    oyna.bat                                              # çift tıkla: harita sorar, yerel sunucu + ajan + DDNet
    python tee/tools/ddbot.py --map Dandelinux            # yerel sunucuyu da açar
    python tee/tools/ddbot.py --map Dandelinux --no-server   # sunucu zaten açıksa
    python tee/tools/ddbot.py --host 185.123.45.67 --port 8303  # uzak sunucuya bağlanır

İzlemek için DDNet'i aç ve F1 konsoluna `connect <host>:<port>` yaz (varsayılan: 127.0.0.1:8303).
Durdurmak için Ctrl+C.

Freeze'de 2 saniye kalırsa ya da 15 saniye ilerleyemezse `kill` atar.

Yardım modu: DDNet konsoluna (F1) bir kez `bind p "say .yol"` yaz. Sohbete `.kill` yazınca ajan kill atıp baştan oynar. `.kurtar`: donduysan ajan oynayarak yanına gelir
(gerisindeysen kill atıp baştan), hook ve çekiçle çıkarır, sonra haritasına devam eder. `.bg`: birlikte gidin (seni bekler, donarsan kurtarır, o donunca sen
kurtarırsın); tekrar `.bg`: kapanır. p: ajan senin
durduğun noktaya ışınlanır ve oradan oynar (takılınca aynı noktaya döner). Tekrar p: durur.

Protokol (0.6 + DDNet) referansı: ext/ddnet/src/engine/shared/{network,network_conn,snapshot,protocol}.cpp/h
"""
import argparse
import ctypes
import os
import shutil
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

import demoio as D  # noqa: E402
import env as E  # noqa: E402
from dataset import ROOT  # noqa: E402
from model import load_policy, tensors  # noqa: E402
from teesim import CAT, S, TeeBatch, _load  # noqa: E402

HOST = "127.0.0.1"  # varsayılan yerel sunucu adresi
DEFAULT_POLICY = os.path.join(ROOT, "runs", "ppo", "colab", "snap_00125M.pt")
SERVER_EXE = r"C:\Program Files (x86)\Steam\steamapps\common\DDraceNetwork\ddnet\DDNet-Server.exe"
CLIENT_EXE = os.path.join(os.path.dirname(SERVER_EXE), "DDNet.exe")
SERVER_DIR = os.path.join(ROOT, "runs", "ddnet_server")
MAP_FILES = os.path.join(ROOT, "data", "maps", "from_demos")
NETVERSION = "0.6 626fce9a778df4d4"
DDNET_VERSION = 20030

CTRL, RESEND, COMPRESSION, CONNLESS = 4, 16, 32, 8
VITAL = 1
C_CONNECT, C_CONNECTACCEPT, C_ACCEPT, C_CLOSE = 1, 2, 3, 4
# sistem mesajları
INFO, MAP_CHANGE, CON_READY, SNAP, SNAPEMPTY, SNAPSINGLE = 1, 2, 4, 5, 6, 7
READY, ENTERGAME, INPUT, PING, PING_REPLY = 14, 15, 16, 22, 23
RCON_CMD, RCON_AUTH = 17, 18
# oyun mesajları
SV_CHAT, SV_READYTOENTER, CL_SAY, CL_STARTINFO, CL_KILL = 3, 8, 17, 20, 22
HELP_WORD = ".yol"  # oyunda: bind p "say .yol"
KILL_WORD = ".kill"
RESCUE_WORD = ".kurtar"  # ajan yanına gelip bir kez kurtarır, sonra kaldığı yerden devam eder
TOGETHER_WORD = ".bg"  # birlikte git (tekrar yazınca kapanır)


def pack_int(v):
    """DDNet CVariableInt."""
    out = bytearray()
    byte = 0
    if v < 0:
        byte |= 0x40
        v = ~v
    byte |= v & 0x3F
    v >>= 6
    while v:
        out.append(byte | 0x80)
        byte = v & 0x7F
        v >>= 7
    out.append(byte)
    return bytes(out)


def pack_str(s):
    return s.encode() + b"\0"


class Reader:
    def __init__(self, data):
        self.d, self.i = data, 0

    def int(self):
        d, i = self.d, self.i
        sign = (d[i] >> 6) & 1
        v, shift = d[i] & 0x3F, 6
        while d[i] & 0x80:
            i += 1
            v |= (d[i] & 0x7F) << shift
            shift += 7
        self.i = i + 1
        return v ^ -sign

    def str(self):
        end = self.d.index(0, self.i)
        s = self.d[self.i:end].decode("utf-8", "replace")
        self.i = end + 1
        return s

    def raw(self, n):
        out = self.d[self.i:self.i + n]
        self.i += n
        return out


def system(msg, payload=b""):
    return pack_int((msg << 1) | 1) + payload


def game(msg, payload=b""):
    return pack_int(msg << 1) + payload


class Connection:
    """UDP üzerinde DDNet bağlantı katmanı (güvenilir parçalar, onay, güvenlik belirteci)."""

    def __init__(self, port, host=HOST):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.connect((host, port))
        self.sock.settimeout(0.02)
        self.token = b"\xff\xff\xff\xff"
        self.seq = self.ack = 0
        self.unacked = []  # [seq, veri, gönderim zamanı]
        self.queue = []
        self.want_resend = False
        lib = _load()
        self.huff = lib.ts_huffman_decompress
        self.huff.restype = ctypes.c_int
        self.huff.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        self.buf = ctypes.create_string_buffer(65536)

    def _send(self, flags, chunks, data):
        head = bytes((((flags << 2) & 0xFC) | ((self.ack >> 8) & 3), self.ack & 0xFF, chunks))
        self.sock.send(head + data + self.token)

    def control(self, msg, extra=b""):
        self._send(CTRL, 0, bytes((msg,)) + extra)

    @staticmethod
    def _chunk(data, seq):
        flags = VITAL if seq is not None else 0
        size = len(data)
        head = bytearray((((flags & 3) << 6) | ((size >> 4) & 0x3F), size & 0xF))
        if flags:
            head[1] |= (seq >> 2) & 0xF0
            head.append(seq & 0xFF)
        return bytes(head) + data

    def send(self, data, vital=True):
        seq = None
        if vital:
            self.seq = (self.seq + 1) % 1024
            seq = self.seq
            self.unacked.append([seq, data, time.time()])
        self.queue.append(self._chunk(data, seq))

    def flush(self):
        now = time.time()
        for u in self.unacked:
            if now - u[2] > 1.0:
                u[2] = now
                self.queue.append(self._chunk(u[1], u[0]))
        if not self.queue and not self.want_resend:
            return
        flags = RESEND if self.want_resend else 0
        self.want_resend = False
        batch, size = [], 0
        for c in self.queue:
            if batch and size + len(c) > 1300:
                self._send(flags, len(batch), b"".join(batch))
                batch, size = [], 0
            batch.append(c)
            size += len(c)
        self._send(flags, len(batch), b"".join(batch))
        self.queue = []

    def _acked(self, ack):
        def done(seq):  # seq, ack'ten geride mi (1024'lük halka)
            return (ack - seq) % 1024 < 512

        self.unacked = [u for u in self.unacked if not done(u[0])]

    def connect(self):
        for _ in range(50):
            self.control(C_CONNECT, b"TKEN")
            try:
                data = self.sock.recv(2048)
            except (socket.timeout, ConnectionResetError):
                time.sleep(0.2)
                continue
            if len(data) >= 12 and (data[0] >> 2) & CTRL and data[3] == C_CONNECTACCEPT and data[4:8] == b"TKEN":
                self.token = data[8:12]
                self.control(C_ACCEPT)
                return
        raise ConnectionError("sunucu yanıt vermiyor (açık mı?)")

    def receive(self):
        """Bir UDP paketi bekler; içindeki mesajları (bayt dizileri) döndürür."""
        try:
            data = self.sock.recv(2048)
        except (socket.timeout, ConnectionResetError):
            return []
        if len(data) < 3:
            return []
        flags = data[0] >> 2
        if flags & CONNLESS:
            return []
        self._acked(((data[0] & 3) << 8) | data[1])
        count, body = data[2], data[3:]
        if flags & COMPRESSION:
            n = self.huff(body, len(body), self.buf, len(self.buf))
            if n < 0:
                return []
            body = self.buf.raw[:n]
        body = body[:-4]  # güvenlik belirteci
        if flags & RESEND:
            for u in self.unacked:
                u[2] = 0.0
        if flags & CTRL:
            if body and body[0] == C_CLOSE:
                raise ConnectionError("sunucu bağlantıyı kapattı: " + body[1:].split(b"\0")[0].decode("utf-8", "replace"))
            return []
        out, p = [], 0
        for _ in range(count):
            if p + 2 > len(body):
                break
            cflags = (body[p] >> 6) & 3
            size = ((body[p] & 0x3F) << 4) | (body[p + 1] & 0xF)
            seq = None
            if cflags & VITAL:
                seq = ((body[p + 1] & 0xF0) << 2) | body[p + 2]
                p += 3
            else:
                p += 2
            chunk = body[p:p + size]
            p += size
            if seq is not None:
                if seq == (self.ack + 1) % 1024:
                    self.ack = seq
                else:
                    if (seq - self.ack) % 1024 < 512:  # ileride: arada kayıp var
                        self.want_resend = True
                    continue
            out.append(chunk)
        return out


class Agent:
    """Oyundan gelen satırdan (demoio sütunları) gözlem kurar ve aksiyon seçer."""

    def __init__(self, net, key, temperature):
        self.bank = E.MapBank.load_keys([key])
        self.net, self.temperature = net, temperature
        self.teemap = self.bank.teemaps[0]
        self.hist = net.config.get("hist", 0)
        self.reset()

    def reset(self):
        self.past = np.zeros((max(self.hist, 1), E.HIST_SLOT), np.float32)
        self.path = np.array([self.bank.path_lo[0]])
        self.best, self.progress_at, self.frozen_at, self.prev_vx = np.inf, None, None, 0.0

    def state(self, row):
        c = D.C
        st = np.zeros(S.DIM, np.float32)
        x, y, tick = float(row[c["x"]]), float(row[c["y"]]), int(row[c["tick"]])
        st[S.POS_X], st[S.POS_Y] = x, y
        st[S.VEL_X], st[S.VEL_Y] = row[c["vel_x"]] / 256, row[c["vel_y"]] / 256
        st[S.HOOK_STATE], st[S.HOOK_TICK] = row[c["hook_state"]], row[c["hook_tick"]]
        st[S.HOOK_X], st[S.HOOK_Y] = row[c["hook_x"]], row[c["hook_y"]]
        st[S.JUMPED], st[S.JUMPS] = row[c["jumped"]], row[c["jumps"]]
        st[S.JUMPED_TOTAL] = max(row[c["jumped_total"]], 0)
        cats = self.teemap.categories

        def solid(px, py):
            tx = min(max(int(round(px)) // 32, 0), cats.shape[1] - 1)
            ty = min(max(int(round(py)) // 32, 0), cats.shape[0] - 1)
            return cats[ty, tx] in (CAT.SOLID, CAT.NOHOOK)

        st[S.GROUNDED] = solid(x + 14, y + 19) or solid(x - 14, y + 19)
        end = int(row[c["freeze_end"]])
        st[S.FREEZE_TIME] = max(end - tick, 0) if end > 0 else 0
        st[S.DEEP_FROZEN] = end == -1
        flags = int(row[c["flags"]])
        st[S.LIVE_FROZEN] = bool(flags & D.FLAG["MOVEMENTS_DISABLED"])
        st[S.ENDLESS_HOOK] = bool(flags & D.FLAG["ENDLESS_HOOK"])
        st[S.ENDLESS_JUMP] = bool(flags & D.FLAG["ENDLESS_JUMP"])
        st[S.ALIVE] = 1
        vx = float(st[S.VEL_X])
        if abs(vx) < 0.001:
            st[S.COLLIDING] = 1 if self.prev_vx > 0 else 2 if self.prev_vx < 0 else 0
        self.prev_vx = vx
        return st

    def decide(self, row):
        """-> (TeeBatch girdisi [yön, hedef_x, hedef_y, zıplama, hook], kill gerekli mi)."""
        st = self.state(row)
        tick = int(row[D.C["tick"]])
        obs = self.bank.observe(0, st[None])
        if self.hist:
            obs["vec"] = np.concatenate([obs["vec"], self.past.reshape(1, -1)], axis=1)
        with torch.inference_mode():
            logits, _ = self.net(*tensors(obs))
        if self.temperature > 0:
            a = np.array([int(torch.multinomial(torch.softmax(l[0] / self.temperature, 0), 1)) for l in logits])
        else:
            a = np.array([int(l[0].argmax()) for l in logits])
        if self.hist:
            ang = a[3] * (2 * np.pi / self.net.config["n_aim"])
            slot = [np.clip(st[S.VEL_X] / 15, -4, 4), np.clip(st[S.VEL_Y] / 15, -4, 4), a[0] - 1, a[1], a[2],
                    np.cos(ang), np.sin(ang)]
            self.past = np.concatenate([self.past[1:], np.array([slot], np.float32)])

        frozen = st[S.FREEZE_TIME] > 0 or st[S.DEEP_FROZEN] > 0
        self.frozen_at = (self.frozen_at or tick) if frozen else None
        self.path, rem, _ = self.bank.remaining(np.array([0]), self.path, st[None, [S.POS_X, S.POS_Y]])
        if self.progress_at is None or (not frozen and rem[0] < self.best - 1):
            self.best = min(self.best, rem[0]) if np.isfinite(rem[0]) else self.best
            self.progress_at = tick
        kill = bool((self.frozen_at and tick - self.frozen_at >= 100) or tick - self.progress_at >= 750)
        return E.decode_action(a[None], self.net.config["n_aim"])[0], kill


def players(items):
    """Snapshot'taki tee'ler: {id: (x, y, donuk mu)}."""
    ddnet = next((k & 0xFFFF for k, v in items.items() if k >> 16 == 0 and v[:4] == D._DDNET_CHARACTER_UUID), None)
    out = {}
    for k, v in items.items():
        if k >> 16 == D._OBJ_CHARACTER:
            extra = items.get((ddnet << 16) | (k & 0xFFFF)) if ddnet is not None else None
            out[k & 0xFFFF] = (v[1], v[2], bool(extra and extra[1] != 0))  # extra[1] = freeze_end
    return out


class Buddy:
    """Arkadaş davranışları (elle yazılmış, öğrenilmiş değil: ajan diğer oyuncuları görerek eğitilmedi).

    Kurtarma ışınlanmasız: ajan haritayı oynayarak gelir, oyuncu hook menziline girince tuşları bırakıp hook'la çeker ve
    çekiçle uyandırır. Ajan yalnız bitiş yönüne gitmeyi bildiğinden, oyuncu gerisindeyse kill atıp baştan gelir.
    """

    def __init__(self, teemap):
        self.cats = teemap.categories
        self.safe, self.frozen_at = {}, {}
        self.job, self.fire = None, 0
        self.sim = TeeBatch(teemap, 1, 0)  # "burada durabilir miyim" denemesi için

    def brake(self, row):
        """Tuşlar bırakılıp frenlenirse güvenle yere inilip durulur mu (simülatörde 2 sn dener).
        -> frenlemek için yön (-1, 0, 1) ya da None (duramaz, oynamaya devam)."""
        c = D.C
        pos = np.array([[row[c["x"]], row[c["y"]]]], np.float32)
        self.sim.reset(np.ones(1, bool), pos=pos, started=np.zeros(1, np.int32))
        self.sim.set_motion(np.array([[row[c["vel_x"]], row[c["vel_y"]], row[c["jumped"]], max(row[c["jumped_total"]], 0),
                                       row[c["jumps"]], 0, 0, 0]], np.int32))
        first = None
        for _ in range(50):
            st = self.sim.state()[0]
            d = int(-np.sign(st[S.VEL_X])) if abs(st[S.VEL_X]) > 1.5 else 0
            first = d if first is None else first
            self.sim.step(np.array([[d, 0, -1, 0, 0]], np.int32), repeat=2)
            st = self.sim.state()[0]
            if st[S.FREEZE_TIME] > 0 or not st[S.ALIVE]:
                return None
        return first if st[S.GROUNDED] and abs(st[S.VEL_X]) < 2 else None

    def cat(self, x, y):
        h, w = self.cats.shape
        return self.cats[min(max(int(y) // 32, 0), h - 1), min(max(int(x) // 32, 0), w - 1)]

    def grounded(self, x, y):
        return self.cat(x, y + 19) in (CAT.SOLID, CAT.NOHOOK)

    def observe(self, tick, others):
        for i, (x, y, frozen) in others.items():
            if frozen:
                self.frozen_at.setdefault(i, tick)
            else:
                self.frozen_at.pop(i, None)
                self.safe[i] = (x, y)  # donmadan önceki son konum

    def visible(self, a, b):
        """a'dan b'ye hook yolu: arada duvar yok mu."""
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) // 8) + 1
        return all(self.cat(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) not in (CAT.SOLID, CAT.NOHOOK)
                   for k in range(1, n))

    def in_range(self, me, other):
        return (other[0] - me[0]) ** 2 + (other[1] - me[1]) ** 2 <= 340 ** 2 and self.visible(me[:2], other[:2])

    def start(self, tick, target):
        self.job = {"target": target, "at": tick, "engaged": None, "free": 0}

    def step(self, tick, others, me):
        """-> (durum, 10'luk girdi). durum: 'gel' (ajan oynayarak yaklaşsın) | 'cek' (girdiyi uygula) | 'bitti' | 'yok'."""
        job = self.job
        other = others.get(job["target"])
        job["free"] = job["free"] + 2 if other is not None and not other[2] else 0
        if other is None or job["free"] >= 16 or tick - job["at"] > 4500:
            self.job = None
            return ("bitti" if other is not None and not other[2] else "yok"), None
        if job["engaged"] is not None and (me[2] or tick - job["engaged"] > 250):
            job["engaged"] = None
        if job["engaged"] is None:
            if me[2] or not self.in_range(me, other):
                return "gel", None
            job["engaged"] = tick
        age = tick - job["engaged"]
        dx, dy = other[0] - me[0], other[1] - me[1]
        dist = (dx * dx + dy * dy) ** 0.5
        hook = int(age >= 4 and dist > 48 and age % 60 < 52)
        if self.fire & 1 or (dist <= 62 and (age // 2) % 9 == 0):
            self.fire += 1  # sayaç tek: ateşe basılı, çift: bırakıldı
        return "cek", (0, dx or 1, dy, 0, self.fire, hook, 1, 1, 0, 0)  # wanted_weapon 1 = çekiç


def find_key(name):
    """Harita adı (crc'li ya da crc'siz) -> işlenmiş harita anahtarı."""
    keys = [f[:-4] for f in os.listdir(E.PROCESSED) if f.endswith(".npz")]
    hit = [k for k in keys if k.lower() == name.lower()] or [k for k in keys if k.rsplit("_", 1)[0].lower() == name.lower()]
    if not hit:
        raise SystemExit(f"harita bulunamadı: {name}")
    return hit[0]


def free_port(port):
    """port doluysa (ör. DDNet menüsünden açılmış bir sunucu) sıradaki boş port."""
    for p in range(port, port + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                s.bind(("0.0.0.0", p))  # yalnız yoklama; hemen kapanır
                return p
            except OSError:
                continue
    raise SystemExit("boş port yok")



def start_server(key, port, rcon):
    os.makedirs(os.path.join(SERVER_DIR, "maps"), exist_ok=True)
    shutil.copyfile(os.path.join(MAP_FILES, key + ".map"), os.path.join(SERVER_DIR, "maps", key + ".map"))
    with open(os.path.join(SERVER_DIR, "storage.cfg"), "w", encoding="utf-8") as f:
        f.write("add_path $CURRENTDIR\nadd_path $DATADIR\n")  # kullanıcının DDNet klasörüne yazılmasın
    if not os.path.exists(SERVER_EXE):
        raise SystemExit(f"DDNet sunucusu bulunamadı: {SERVER_EXE}")
    # sv_register 0 ve bindaddr: sunucu dışarıdan görünmez, ana listeye yazılmaz
    commands = [f'sv_map "{key}"', f"sv_port {port}", f"bindaddr {HOST}", "sv_register 0", 'sv_name "TeeAI yerel"',
                "sv_inactivekick 0", "sv_kill_delay 0", "sv_spamprotection 0",
                "sv_test_cmds 1",  # yardım modunda ajanı ışınlamak için (rcon); tee'ler birbirine dokunabilir
                f'sv_rcon_password "{rcon}"']
    log = open(os.path.join(SERVER_DIR, f"server_{port}.log"), "w")
    return subprocess.Popen([SERVER_EXE, *commands], cwd=SERVER_DIR, stdout=log, stderr=subprocess.STDOUT)


def play(conn, net, temperature, seconds, verbose, rcon):
    snaps, parts = {}, {}
    ack_tick, agent, key, buddy = -1, None, None, None
    friend, far_since = None, None
    ingame = False
    stats = {"snapshots": 0, "kills": 0}
    last_kill, last_report, best_overall = 0.0, time.time(), 0.0
    start_rem = None
    started = time.time()
    local_id, joined, here = None, False, (0, 0)
    mode, point = "oyna", None  # oyna: kendi başına | yardim: noktadan göster | bekle: dur | birlikte

    def say(text):
        conn.send(game(CL_SAY, pack_int(0) + pack_str(text)))

    def command(text):
        conn.send(system(RCON_CMD, pack_str(text)))

    def to_point():  # kayıtlı noktaya ışınlan (move_raw göreli taşır ve hızı sıfırlar), freeze'i çöz
        command(f"move_raw {point[0] - here[0]} {point[1] - here[1]}")
        command("unfreeze")

    conn.send(system(0, uuid_of("clientver@ddnet.tw") + os.urandom(16) + pack_int(DDNET_VERSION) + pack_str("TeeAI yerel bot")))
    conn.send(system(INFO, pack_str(NETVERSION) + pack_str("")))
    conn.flush()
    last_recv = time.time()
    while seconds <= 0 or time.time() - started < seconds:
        msgs = conn.receive()
        if msgs:
            last_recv = time.time()
        elif time.time() - last_recv > 10:
            raise ConnectionError("sunucudan 10 saniyedir veri yok")
        for m in msgs:
            r = Reader(m)
            head = r.int()
            msg, is_system = head >> 1, head & 1
            if is_system:
                if msg == MAP_CHANGE:
                    name, crc = r.str(), r.int() & 0xFFFFFFFF
                    key = find_key(name if os.path.exists(os.path.join(E.PROCESSED, name + ".npz")) else f"{name}_{crc:08x}")
                    agent = Agent(net, key, temperature)
                    buddy = Buddy(agent.teemap)
                    snaps, parts, ack_tick = {}, {}, -1
                    print("harita:", key)
                    conn.send(system(READY))
                elif msg == CON_READY:
                    info = (pack_str("TeeAI") + pack_str("bot") + pack_int(-1) + pack_str("default")
                            + pack_int(0) + pack_int(0) + pack_int(0))
                    conn.send(game(CL_STARTINFO, info))
                elif msg == PING:
                    conn.send(system(PING_REPLY), vital=False)
                elif msg in (SNAP, SNAPSINGLE, SNAPEMPTY) and agent is not None:
                    tick = r.int()
                    base = tick - r.int()
                    data = b""
                    if msg == SNAP:
                        total, part, _, size = r.int(), r.int(), r.int(), r.int()
                        got = parts.setdefault(tick, {})
                        got[part] = r.raw(size)
                        if len(got) < total:
                            continue
                        data = b"".join(got[i] for i in range(total))
                    elif msg == SNAPSINGLE:
                        _, size = r.int(), r.int()
                        data = r.raw(size)
                    parts = {t: v for t, v in parts.items() if t > tick}
                    if base != -1 and base not in snaps:
                        ack_tick = -1  # taban kaybolmuş: sunucudan tam görüntü iste
                        continue
                    prev = snaps.get(base, {})
                    items = D._apply_delta(prev, D._packed_ints(data)) if data else dict(prev)
                    snaps[tick] = items
                    snaps = {t: v for t, v in snaps.items() if t > tick - 150}
                    ack_tick = tick
                    stats["snapshots"] += 1
                    action = np.zeros(5, np.int64)
                    action[2] = -1
                    local_id, row = D._local_row(tick, items)
                    if row is None:
                        agent.reset()  # ölü: yeniden doğmayı bekle
                        start_rem = None
                    else:
                        row = np.array([row], np.int64).astype(np.int32)
                        D._evolve(row, agent.teemap)
                        here = (int(row[0][D.C["x"]]), int(row[0][D.C["y"]]))
                        if not joined:
                            joined = True
                            say("/showall 1")  # oyuncuyu uzaktayken de görmek için
                            if rcon:
                                conn.send(system(RCON_AUTH, pack_str("") + pack_str(rcon) + pack_int(1)))
                        if mode == "bekle":
                            kill = False
                        else:
                            action, kill = agent.decide(row[0])
                        if np.isfinite(agent.best):
                            start_rem = start_rem if start_rem is not None else agent.best
                            best_overall = max(best_overall, start_rem - agent.best)
                        if mode == "birlikte" and not buddy.job:
                            # arkadaş beklenir: ajan donunca oyuncu kurtarır; 15 sn gelmezse kill
                            kill = agent.frozen_at is not None and tick - agent.frozen_at >= 750
                        if kill and time.time() - last_kill > 1.0:
                            if mode == "yardim":
                                to_point()  # takıldı: aynı noktadan yeniden göster
                            else:
                                conn.send(game(CL_KILL))
                            stats["kills"] += 1
                            last_kill = time.time()
                            if verbose:
                                print(f"kill #{stats['kills']} @ tile ({row[0][D.C['x']] // 32}, {row[0][D.C['y']] // 32})")
                            agent.reset()
                            start_rem = None
                    d, tx, ty, jump, hook = (int(v) for v in action)
                    inputs = (d, tx, ty, jump, buddy.fire, hook, 1, 0, 0, 0)  # player_flags = PLAYING
                    everyone = players(items)
                    if rcon and row is not None and local_id in everyone:
                        me = everyone.pop(local_id)
                        buddy.observe(tick, everyone)
                        idle = (0, 0, -1, 0, buddy.fire, 0, 1, 0, 0, 0)

                        def left(x, y):  # bitişe kalan yol [tile]
                            rem = agent.bank.remaining(np.array([0]), agent.path, np.array([[x, y]], np.float32))[1]
                            return float(rem[0])

                        def passed(i):  # arkadaşın gerisinde mi kaldığı: ajan ondan bu kadar tile önde
                            there = left(*everyone[i][:2]) if i in everyone else np.inf
                            if not np.isfinite(there) and i in buddy.safe:  # freeze içinde yol tanımsız olabilir
                                there = left(*buddy.safe[i])
                            ahead = there - left(me[0], me[1])
                            return ahead if np.isfinite(ahead) else 0.0

                        def restart():
                            nonlocal last_kill
                            if time.time() - last_kill > 3.0 and passed(buddy.job["target"] if buddy.job else friend) > 6:
                                conn.send(game(CL_KILL))  # geri yürümeyi bilmiyor: baştan gelir
                                last_kill = time.time()
                                agent.reset()

                        mate = everyone.get(friend)
                        if mode == "birlikte" and buddy.job is None and mate is not None and mate[2]:
                            if tick - buddy.frozen_at.get(friend, tick) >= 50:
                                buddy.start(tick, friend)
                        if buddy.job is not None:
                            what, helping = buddy.step(tick, everyone, me)
                            if what == "cek":
                                inputs = helping
                                agent.reset()
                            elif what == "gel" and not buddy.in_range(me, everyone[buddy.job["target"]]):
                                restart()
                        elif mode == "birlikte":
                            if mate is None:
                                inputs = idle  # arkadaş ölü: bekle
                            elif not me[2]:
                                ahead = passed(friend)
                                far_since = (far_since or tick) if ahead > 40 else None
                                if far_since and tick - far_since >= 250:
                                    restart()  # arkadaş çok geride (ör. baştan başladı)
                                    far_since = None
                                elif ahead > -3:  # arkadaşa yetişti ya da önde: güvenliyse dur ve bekle
                                    stop = buddy.brake(row[0])
                                    if stop is not None:
                                        inputs = (stop, 0, -1, 0, buddy.fire, 0, 1, 0, 0, 0)
                                        agent.progress_at = tick
                    conn.send(system(INPUT, pack_int(ack_tick) + pack_int(tick + 1) + pack_int(40)
                                     + b"".join(pack_int(v) for v in inputs)), vital=False)
            elif msg == SV_CHAT and agent is not None:
                _, sender, text = r.int(), r.int(), r.str()
                word = text.strip().lower()
                words = (HELP_WORD, KILL_WORD, RESCUE_WORD, TOGETHER_WORD)
                if word not in words or sender < 0 or sender == local_id:
                    continue
                everyone = players(snaps.get(ack_tick, {}))
                if word == RESCUE_WORD:
                    if sender not in everyone:
                        say("seni göremiyorum")
                    elif not everyone[sender][2]:
                        say("donuk değilsin")
                    elif buddy.job is None:
                        buddy.start(ack_tick, sender)
                        mode = "birlikte" if mode == "birlikte" else "oyna"
                        say("geliyorum")
                    continue
                if word == TOGETHER_WORD:
                    mode = "oyna" if mode == "birlikte" else "birlikte"
                    friend, far_since = sender, None
                    agent.reset()
                    say("birlikte gidiyoruz" if mode == "birlikte" else "tek başıma devam")
                    continue
                if word == KILL_WORD:  # kill atar ve baştan kendi başına oynar
                    conn.send(game(CL_KILL))
                    mode = "oyna"
                    buddy.job = None
                    agent.reset()
                    continue
                if mode == "yardim":
                    mode = "bekle"
                    say("yardım kapandı")
                    continue
                other = snaps.get(ack_tick, {}).get((D._OBJ_CHARACTER << 16) | sender)
                if other is None:
                    say("seni göremiyorum (ölü ya da izleyici misin?)")
                    continue
                mode, point = "yardim", (other[1], other[2])
                agent.reset()
                to_point()
                say("buradan gösteriyorum (kapatmak için tekrar p)")
                print(f"yardım: tile ({point[0] // 32}, {point[1] // 32})")
            elif msg == SV_READYTOENTER and not ingame:
                conn.send(system(ENTERGAME))
                ingame = True
                print("oyuna girildi")
        conn.flush()
        if time.time() - last_report > 10:
            last_report = time.time()
            print(f"{time.time() - started:5.0f} sn | snapshot {stats['snapshots']} | kill {stats['kills']} | "
                  f"en uzun ilerleme {best_overall:.0f} tile", flush=True)
    stats["best_tiles"] = best_overall
    return stats


def uuid_of(name):
    return b"".join((v & 0xFFFFFFFF).to_bytes(4, "big") for v in D._ddnet_uuid_ints(name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="Dandelinux")
    ap.add_argument("--policy", default=DEFAULT_POLICY)
    ap.add_argument("--host", default=HOST, help="hedef sunucu IP adresi veya alan adı (varsayılan: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8303)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--seconds", type=float, default=0, help="0: Ctrl+C'ye kadar")
    ap.add_argument("--no-server", action="store_true", help="sunucu zaten açık (yerel sunucu başlatma)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--rcon", default=None, help="--no-server ile: o sunucunun rcon şifresi (yardım modu için)")
    ap.add_argument("--game", action="store_true", help="DDNet'i de açıp bu sunucuya bağla")
    args = ap.parse_args()
    if args.host not in ("127.0.0.1", "localhost"):
        args.no_server = True
    torch.set_num_threads(2)
    net = load_policy(args.policy)
    rcon = args.rcon or (None if args.no_server else os.urandom(8).hex())
    if not args.no_server:
        key = find_key(args.map)
        wanted, args.port = args.port, free_port(args.port)
        if args.port != wanted:
            print(f"{wanted} portu dolu (başka bir sunucu açık); {args.port} kullanılıyor")
    server = None if args.no_server else start_server(key, args.port, rcon)
    try:
        time.sleep(0 if args.no_server else 1.5)
        conn = Connection(args.port, host=args.host)
        conn.connect()
        print(f"bağlandı: {args.host}:{args.port} (izlemek için DDNet'te bu adrese bağlan)")
        if args.game:
            subprocess.Popen([CLIENT_EXE, f"connect {args.host}:{args.port}"], cwd=os.path.dirname(CLIENT_EXE))
        try:
            print(play(conn, net, args.temperature, args.seconds, not args.quiet, rcon))
        finally:
            conn.control(C_CLOSE)
    except KeyboardInterrupt:
        print("durduruldu")
    finally:
        if server is not None:
            server.terminate()


if __name__ == "__main__":
    main()
