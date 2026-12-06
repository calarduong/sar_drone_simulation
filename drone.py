import numpy as np

from common import (voronoi, cells_seen, bayes, resolved, planner_scores, grow, energy_per_cell,
                    lawn_plan, lawn_target, flight_power, grid_shape, map_size)
from radio import default_phy, pick_mcs, p_arrive, tx_energy
from channel import Frame
from value import predict_first_look, message_value


class Drone:
    # one drone's brain. it only gets its own GPS and battery, its own camera frames
    # (late by d_det), radio frames that arrived, and MAC ACK results. it never sees the World.

    def __init__(self, i, S, prior, centers, launch_pos, launch_batt, gs_id):
        N, M = S["n_drones"], prior.size
        self.i, self.S, self.N, self.M, self.gs = i, S, N, M, gs_id
        self.prior, self.centers = prior, centers
        self.size = map_size(S)
        self.grid_x, self.grid_y = grid_shape(S)
        self.E_cell = energy_per_cell(S)
        self.phy = dict(default_phy, n_path=S["n_path"], sigma_dB=S["sigma_dB"])
        self.lawn = lawn_plan(S) if S["planner"] == "lawnmower" else None

        # own state
        self.pos = np.array(launch_pos[i], float)
        self.batt = float(launch_batt[i])
        self.vel_cmd = np.zeros(2)

        # belief map, cells this drone resolved, and cells it knows are resolved by anyone
        self.belief = prior.copy()
        self.own_res = np.zeros(M, bool)
        self.known = np.zeros(M, bool)

        # what this drone last heard about each neighbor, and what each neighbor knows
        self.est_pos = np.array(launch_pos, float)
        self.est_vel = np.zeros((N, 2))
        self.t_heard = np.zeros(N)
        self.est_batt = np.array(launch_batt, float)
        self.from_l = np.zeros((N, M), bool)
        self.acked = np.zeros((N, M), bool)
        self.sent_cells = {}
        self.new_cells = []
        self.last_tx = 0.0
        self.t_data = np.zeros(N)

        # detections waiting for, or on their way to, the ground station
        self.pending = {}
        self.in_flight = {}
        self.reported = set()

        # shadow copy of each neighbor's belief map, predicted from its reported path
        self.shadow = np.tile(prior, (N, 1))
        self.shadow_res = np.zeros((N, M), bool)

        self.inbox = []
        self.log = []

    def camera(self, t_avail, seen, z):
        # queue a camera frame; YOLO results are usable only from t_avail
        self.inbox.append((t_avail, "frame", (np.array(seen), np.array(z, bool))))

    def radio_receive(self, frame, t_arr):
        # queue an arrived radio frame, and answer a data frame with an application ACK
        self.inbox.append((t_arr, "rx", frame))
        if frame.kind == "data":
            d = np.linalg.norm(self.pos - self.est_pos[frame.src])
            return [Frame(self.i, "appack", [frame.src], True, self.S["ack_bits"], self._mcs(d),
                          dict(ack_of=frame.payload["msg_id"]), t_arr + self.S["d_comp"])]
        return []

    def _mcs(self, d_est):
        # pick the data rate from the estimated distance (or the fixed rate if set)
        if self.S["fixed_mcs"] is not None:
            return int(self.S["fixed_mcs"])
        return pick_mcs(d_est, self.phy)

    def mac_result(self, frame, ok, t):
        # queue the MAC result (delivered or not) of a frame this drone sent
        self.inbox.append((t, "mac", (frame.fid, frame.kind, ok)))

    def _process(self, t):
        # use every queued item that has arrived by time t, oldest first
        S = self.S
        ready = sorted([e for e in self.inbox if e[0] <= t], key=lambda e: e[0])
        self.inbox = [e for e in self.inbox if e[0] > t]
        for t_e, kind, data in ready:
            if kind == "frame":
                # camera frame: update the belief, record newly resolved cells and new detections
                seen, z = data
                self.belief[seen] = bayes(S, self.belief[seen], z)
                done = seen[~self.known[seen] & resolved(S, self.belief[seen])]
                self.own_res[done] = True
                self.known[done] = True
                self.new_cells += done.tolist()
                for c in done[self.belief[done] >= S["tau_up"]]:
                    if int(c) not in self.reported:
                        self.pending[int(c)] = (t_e, float(self.belief[c]))
            elif kind == "rx":
                f = data
                l = f.src
                if f.kind == "kin":
                    # position message: keep the newest position and velocity of drone l
                    if f.payload["t"] >= self.t_heard[l]:
                        self.est_pos[l] = f.payload["pos"]
                        self.est_vel[l] = f.payload["vel"]
                        self.t_heard[l] = f.payload["t"]
                elif f.kind == "data":
                    # belief map message: these cells are resolved, and l knows them
                    cells = f.payload["cells"]
                    self.known[cells] = True
                    self.from_l[l, cells] = True
                    self.est_batt[l] = f.payload["batt"]
                    self.t_data[l] = t_e
                elif f.kind == "appack":
                    # application ACK: l received the cells of that message
                    cells = self.sent_cells.get(f.payload["ack_of"])
                    if cells is not None:
                        self.acked[l, cells] = True
            elif kind == "mac":
                # MAC result of a detection: delivered cells are reported to the ground station
                fid, fkind, ok = data
                if fkind == "det" and fid in self.in_flight:
                    cells = self.in_flight.pop(fid)
                    for c in cells:
                        if ok:
                            self.reported.add(c)
                            self.pending.pop(c, None)

    def _view(self, t):
        # estimate which neighbors are still flying, where they are now, and their batteries
        alive = (t - self.t_heard) <= self.S["alive_timeout"]
        alive[self.i] = True
        guess = self.est_pos + self.est_vel * (t - self.t_heard)[:, None]
        guess = np.clip(guess, 0, self.size - 1e-6)
        guess[self.i] = self.pos
        b = self.est_batt.copy()
        b[self.i] = self.batt
        return alive, guess, b

    def step(self, t, gps_pos, battery):
        # decide this second: new velocity command, belief map message, detection message
        S = self.S
        self.pos = np.array(gps_pos, float)
        self.batt = float(battery)
        self._process(t)
        alive, guess, b_guess = self._view(t)
        self._update_shadow(t, alive)
        owner = voronoi(self.centers, guess, b_guess, alive)

        # plan from where the drone will be once the new command takes effect
        p_then = self.pos + self.vel_cmd * S["d_comp"]
        target = None
        if S["planner"] == "lawnmower":
            target = lawn_target(S, p_then, ~self.known, self.i, self.lawn, self.centers)
        else:
            todo = (owner == self.i) & ~self.known
            if not todo.any():
                todo = ~self.known
            if todo.any():
                target = self.centers[np.argmax(planner_scores(S, p_then, todo, self.belief, self.centers))]
        # fly toward the target at full speed for the rest of the second
        if target is not None:
            step = target - p_then
            n = np.linalg.norm(step)
            reach = S["speed"] * (1 - S["d_comp"])
            new_vel = (step if n <= reach else step / n * reach) / max(1 - S["d_comp"], 1e-9)
        else:
            new_vel = np.zeros(2)

        frames, W = self._decide_data(t, alive, guess, b_guess, owner)
        frames += self._decide_detections(t)
        self.log.append((t, tuple(np.round(new_vel, 9)), tuple((f.kind, tuple(f.payload.get("cells", ())))
                                                                for f in frames)))
        old_vel = self.vel_cmd.copy()
        self.vel_cmd = new_vel
        return old_vel, new_vel, frames, W

    def _update_shadow(self, t, alive):
        # predict what each neighbor's camera saw this second, from its last reported path
        S = self.S
        for l in range(self.N):
            if l == self.i or not alive[l] or t < 1:
                continue
            p = self.est_pos[l] + self.est_vel[l] * (t - S["d_det"] % 1.0 - self.t_heard[l])
            p = np.clip(p, 0, self.size - 1e-6)
            seen = cells_seen(S, p)
            self.shadow[l, seen] = bayes(S, self.shadow[l, seen], np.zeros(seen.size, bool))
            self.shadow_res[l, seen] |= resolved(S, self.shadow[l, seen])

    def _region(self, l, owner):
        # get neighbor l's search region (its strip for the lawnmower, its Voronoi cells otherwise)
        if self.lawn is not None:
            return self.lawn[0] == l
        return owner == l

    def _knows(self, l):
        # cells neighbor l already knows: sent by l, ACKed by l, seen by l, or heard from others
        return self.from_l[l] | self.acked[l] | self.shadow_res[l] | (self.known & ~self.own_res)

    def _at_risk(self, t, alive, guess, owner):
        # find, per neighbor, the cells it does not know and would look at again:
        # soon = within the next T_max seconds, later = anywhere near its region
        S = self.S
        h = max(1, int(round(S["T_max"] - (t - self.last_tx))))
        if S.get("q_horizon") is not None:
            h = int(S["q_horizon"])
        soon, later = {}, {}
        left = self.batt - S["reserve"] * S["battery_J"]
        leaving = S.get("handover", False) and left < flight_power(S, S["speed"]) * S["T_max"]
        for l in range(self.N):
            if l == self.i or not alive[l]:
                continue
            knows = self._knows(l)
            unsent = self.own_res & ~knows
            if not unsent.any():
                soon[l] = later[l] = np.zeros(self.M, bool)
                continue
            region = self._region(l, owner)
            first = predict_first_look(S, guess[l], region, ~knows, self.shadow[l], self.centers, h,
                                       l=l, plan=self.lawn)
            soon[l] = unsent & (first > 0)
            reach = grow(region, self.grid_x, self.grid_y, S["fov"] + S.get("q_band", 0))
            later[l] = unsent & ((first > 0) | reach)
            # battery handover: a drone about to land sends everything it resolved
            if leaving:
                soon[l] = unsent.copy()
                later[l] = unsent.copy()
        return soon, later

    def _decide_data(self, t, alive, guess, b_guess, owner):
        # build the belief map message and decide whether to send it this second
        S = self.S
        if S["policy"] in ("nocomm", "oracle"):
            return [], 0.0
        nbrs = [l for l in range(self.N) if l != self.i and alive[l]]
        if not nbrs:
            return [], 0.0
        # pick one rate for the farthest neighbor, then the chance each neighbor receives it
        d_est = {l: float(np.linalg.norm(self.pos - guess[l])) for l in nbrs}
        mcs = self._mcs(max(d_est.values()))
        p_il = {l: p_arrive(d_est[l], mcs, self.phy) for l in nbrs}

        soon, later = self._at_risk(t, alive, guess, owner)
        value = message_value(S, soon, p_il, self.E_cell)
        value_later = message_value(S, later, p_il, self.E_cell)
        if value is None:
            value = np.zeros(self.M)
            value_later = np.zeros(self.M)

        # choose which cells go in the message
        pay = S["payload"]
        if pay == "value":
            bit_cost = S["lam"] * self.phy["P_radio_W"] * S["bits_per_cell"] / (6.5e6)
            order = np.lexsort((-value_later, -value))
            cells = [int(c) for c in order[:S["max_cells"]] if value_later[c] > bit_cost]
        elif pay == "delta":
            cells = list(self.new_cells)
        elif pay == "full":
            cells = np.flatnonzero(self.own_res).tolist()
        else:
            score = np.zeros(self.M)
            for l in nbrs:
                unsent = self.own_res & ~(self.from_l[l] | self.acked[l])
                inr = self._region(l, owner)
                near = grow(inr, self.grid_x, self.grid_y, 3) & ~inr
                rel = np.where(inr, 1.0, np.where(near, 0.5, 0.0))
                score = np.maximum(score, unsent * rel * self.prior)
            order = np.argsort(-score, kind="stable")
            cells = [int(c) for c in order[:S["max_cells"]] if score[c] > 0]

        # size, energy and total value of the message
        if pay == "full":
            bits = S["data_header"] + self.M * S["belief_bits"]
        else:
            bits = S["data_header"] + len(cells) * S["bits_per_cell"]
        E_tx = tx_energy(bits, mcs, self.phy)
        W = float(value[cells].sum()) if cells else 0.0

        # send rule: periodic sends every `period` seconds; ours sends when value beats energy cost
        if S["policy"] == "periodic":
            want = (int(round(t)) + self.i) % S["period"] == 0
        else:
            want = W > S["lam"] * E_tx or (t - self.last_tx) >= S["T_max"]
        if not want:
            return [], W
        f = Frame(self.i, "data", [l for l in range(self.N) if l != self.i], False, bits, mcs,
                  dict(msg_id=None, cells=np.array(cells, int), batt=self.batt),
                  t + S["d_comp"])
        f.payload["msg_id"] = f.fid
        f.W = W
        self.sent_cells[f.fid] = np.array(cells, int)
        self.last_tx = t
        if pay == "delta":
            self.new_cells = []
        return [f], W

    def _decide_detections(self, t):
        # send every waiting detection, with its image crop, to the ground station in one frame
        S = self.S
        busy = set(c for cs in self.in_flight.values() for c in cs)
        cells = [c for c in self.pending if c not in busy]
        if not cells:
            return []
        gs_pos = np.array(S["ground_station"])
        mcs = self._mcs(float(np.linalg.norm(self.pos - gs_pos)))
        per_cell = S["det_bits_per_cell"] + (S["crop_bits"] if S["gs_verify"] else 0)
        f = Frame(self.i, "det", [self.gs], True, S["data_header"] + per_cell * len(cells), mcs,
                  dict(cells=np.array(cells, int), t_conf={c: self.pending[c][0] for c in cells}),
                  t + S["d_comp"])
        self.in_flight[f.fid] = cells
        return [f]
