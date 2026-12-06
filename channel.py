import math
from collections import deque

from radio import (default_phy, slot, sifs, difs, cw_min, cw_max, retry_limit, ack_time,
                   rx_power_dBm, snr_min_dB, airtime, dbm_to_mw, mcs_sens_dbm)


class Frame:
    # one radio frame stating who sends it, to whom, how big, and its CSMA/CA state
    _next_id = 0

    def __init__(self, src, kind, dests, unicast, bits, mcs, payload, t_ready, scheduled=False):
        # store the frame, its size on air, and its contention window
        Frame._next_id += 1
        self.fid = Frame._next_id
        self.src = src
        self.kind = kind
        self.dests = list(dests)
        self.unicast = unicast
        self.bits = bits
        self.mcs = mcs
        self.payload = payload
        self.t_created = t_ready
        self.t_ready = t_ready
        self.scheduled = scheduled
        self.cw = cw_min
        self.backoff = None
        self.retries = 0
        self.air = airtime(bits, mcs)


class Channel:
    # one shared channel: reserved position slots, CSMA/CA, collisions, hidden drones, ACKs, retries
    def __init__(self, n_nodes, rng, pos_at, on_check, rx, mac_result, spend, phy=default_phy):
        # set up the shared 2.4 GHz channel state
        self.n = n_nodes
        self.rng = rng
        self.pos_at = pos_at
        self.on_check = on_check
        self.rx = rx
        self.mac_result = mac_result
        self.spend = spend
        self.phy = phy
        self.queues = [deque() for _ in range(n_nodes)]
        self.nav = [0.0] * n_nodes
        self.kin = []
        self.reserved = []
        self.open = []
        self.recent = []
        self.log = []

    def submit(self, frame):
        # put a frame at the back of its sender's queue
        self.queues[frame.src].append(frame)

    def reserve_kin(self, start, frame, guard=2 * sifs):
        # reserve a slot for a position message so data frames never collide with it
        self.kin.append((start, frame))
        self.reserved.append((start, start + frame.air + guard))

    def _dist(self, a, b, t):
        # get the true distance between two nodes at time t
        pa, pb = self.pos_at(a, t), self.pos_at(b, t)
        return math.hypot(pa[0] - pb[0], pa[1] - pb[1])

    def _hears(self, n, u, t):
        # check whether node n senses node u's carrier (power above the carrier sense level)
        return rx_power_dBm(self._dist(n, u, t), self.phy) >= self.phy["cs_dBm"]

    def _attempt(self, f, node):
        # get the earliest time a queued frame can start: wait for a quiet channel, back off, skip reserved slots
        if f.t_ready == math.inf or not self.on_check(node):
            return math.inf
        if f.scheduled:
            a = max(f.t_ready, self.nav[node])
            wait = 0.0
        else:
            if f.backoff is None:
                f.backoff = int(self.rng.integers(0, f.cw + 1))
            wait = difs + f.backoff * slot
            a = max(f.t_ready, self.nav[node]) + wait
        moved = True
        while moved:
            moved = False
            for r0, r1 in self.reserved:
                if a < r1 and a + f.air > r0:
                    a = r1 + wait
                    moved = True
        return a

    def _rx_ok(self, tx, r):
        # check whether receiver r decodes the frame: not transmitting itself, power above sensitivity, SINR high enough
        s, e, u, mcs = tx["s"], tx["e"], tx["src"], tx["f"].mcs
        for y in self.recent:
            if y["src"] == r and y["s"] < e and y["e"] > s:
                return False
        fade = self.rng.normal(0.0, self.phy["sigma_dB"]) if self.phy["sigma_dB"] > 0 else 0.0
        S = rx_power_dBm(self._dist(u, r, s), self.phy) + fade
        if S < mcs_sens_dbm[mcs]:
            return False
        I = 0.0
        for y in self.recent:
            if y is tx or y["src"] in (u, r):
                continue
            if y["s"] < e and y["e"] > s:
                I += dbm_to_mw(rx_power_dBm(self._dist(y["src"], r, s), self.phy))
        sinr = S - 10 * math.log10(dbm_to_mw(self.phy["noise_dBm"]) + I)
        return sinr >= snr_min_dB(mcs, self.phy)

    def _ack_ok(self, r, u, t):
        # check whether the MAC ACK makes it back to the sender
        fade = self.rng.normal(0.0, self.phy["sigma_dB"]) if self.phy["sigma_dB"] > 0 else 0.0
        return rx_power_dBm(self._dist(r, u, t), self.phy) + fade >= mcs_sens_dbm[0]

    def _start(self, f, s, node):
        # start sending a frame: spend energy, mark the channel busy for everyone who hears it
        e = s + f.air
        tx = dict(f=f, s=s, e=e, src=node)
        self.open.append(tx)
        self.recent.append(tx)
        self.log.append(tx)
        self.spend(node, self.phy["P_radio_W"] * f.air)
        busy_until = e + (sifs + ack_time if f.unicast else 0.0)
        self.nav[node] = max(self.nav[node], busy_until)
        for n in range(self.n):
            if n == node or not self.on_check(n) or not self._hears(n, node, s):
                continue
            if self.queues[n]:
                h = self.queues[n][0]
                if h.backoff is not None and not h.scheduled and h.t_ready != math.inf:
                    counted = math.floor((s - (max(h.t_ready, self.nav[n]) + difs)) / slot)
                    if counted > 0:
                        h.backoff = max(h.backoff - counted, 0)
            self.nav[n] = max(self.nav[n], busy_until)
        if f.unicast:
            f.t_ready = math.inf
        elif f.kind != "kin":
            self.queues[node].popleft()

    def _judge(self, tx):
        # decide who received a finished frame, then handle ACKs, retries and drops
        f, u, e = tx["f"], tx["src"], tx["e"]
        tx["delivered"] = []
        if f.unicast:
            r = f.dests[0]
            got = self.on_check(r) and self._rx_ok(tx, r)
            if got:
                tx["delivered"].append(r)
                for g in self.rx(r, f, e) or []:
                    self.submit(g)
            if got and self._ack_ok(r, u, e + sifs):
                self.queues[u].popleft()
                self.mac_result(u, f, True, e + sifs + ack_time)
            else:
                f.retries += 1
                if f.retries > retry_limit:
                    self.queues[u].popleft()
                    self.mac_result(u, f, False, e + sifs + ack_time)
                else:
                    f.cw = min(2 * f.cw + 1, cw_max)
                    f.backoff = None
                    f.t_ready = e + sifs + ack_time + slot
        else:
            for r in f.dests:
                if r != u and self.on_check(r) and self._rx_ok(tx, r):
                    tx["delivered"].append(r)
                    for g in self.rx(r, f, e) or []:
                        self.submit(g)

    def run(self, t0, t1):
        # run the channel from t0 to t1, one event at a time
        self.kin.sort(key=lambda x: x[0])
        self.recent = [y for y in self.recent if y["e"] > t0 - 0.5]
        while True:
            attempts = {n: self._attempt(self.queues[n][0], n) for n in range(self.n) if self.queues[n]}
            best = min(attempts.values(), default=math.inf)
            t_kin = self.kin[0][0] if self.kin else math.inf
            t_next = min(best, t_kin)

            limit = min(t_next, t1)
            done = sorted([x for x in self.open if x["e"] < limit], key=lambda x: x["e"])
            if done:
                for x in done:
                    self.open.remove(x)
                    self._judge(x)
                continue
            if t_next >= t1:
                break

            if t_kin <= best:
                s, f = self.kin.pop(0)
                if self.on_check(f.src):
                    self._start(f, s, f.src)
                continue
            starts = [(n, a) for n, a in attempts.items() if a < best + slot]
            for n, a in starts:
                self._start(self.queues[n][0], a, n)
        self.reserved = [r for r in self.reserved if r[1] > t1]
