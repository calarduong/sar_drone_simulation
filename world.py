import numpy as np

from common import make_prior, cells_seen, flight_power, grid_shape, map_size


class World:
    # the truth: people, true positions, batteries and camera noise.
    # drones never read this object directly.

    def __init__(self, S, replay=None, humans_override=None):
        self.S = S
        # give the map, channel, camera and ground station their own random streams,
        # so changing one part never changes what another part sees
        ss = np.random.SeedSequence(S["seed"])
        s_map, s_chan, s_cam, s_gs = ss.spawn(4)
        self.rng_gs = np.random.default_rng(s_gs)
        self.rng_map = np.random.default_rng(s_map)
        self.rng_chan = np.random.default_rng(s_chan)
        self.rng_cam = np.random.default_rng(s_cam)

        N = S["n_drones"]
        grid_x, grid_y = grid_shape(S)
        M = grid_x * grid_y
        self.prior, self.centers = make_prior(S, self.rng_map)
        self.humans = self._place_people(M) if humans_override is None else humans_override.copy()

        # launch every drone from the bottom edge, spread over the middle 40% of the width
        self.size = map_size(S)
        self.pos = np.stack([np.linspace(0.3, 0.7, N) * self.size[0], np.full(N, 5.0)], 1)
        self.launch_pos = self.pos.copy()
        self.batt = np.array([S["battery_start"][i % 4] for i in range(N)]) * S["battery_J"]
        self.launch_batt = self.batt.copy()
        self.on = np.ones(N, bool)
        self.gs = np.array(S["ground_station"], float)

        self.t0 = 0.0
        self.p0 = self.pos.copy()
        self.v_old = np.zeros((N, 2))
        self.v_new = np.zeros((N, 2))

        # draw the camera noise ahead of time, so the k-th look at a cell is the same in every run
        K = 64
        self.u_hit = self.rng_cam.random((M, K))
        self.u_fa = self.rng_cam.random((M, K))
        self.looks = np.zeros(M, int)

        self.replay = replay
        self.cam_log = {}

    def _place_people(self, M):
        # place n_humans people in different cells, more likely where the prior is high
        humans = np.zeros(M, bool)
        p = self.prior / self.prior.sum()
        humans[self.rng_map.choice(M, self.S["n_humans"], replace=False, p=p)] = True
        return humans

    def move(self, t, v_old, v_new):
        # fly every drone for one second: old velocity during d_comp, new velocity after
        dc = self.S["d_comp"]
        self.t0 = t
        self.p0 = self.pos.copy()
        self.v_old = np.where(self.on[:, None], v_old, 0.0)
        self.v_new = np.where(self.on[:, None], v_new, 0.0)
        self.pos = np.clip(self.p0 + self.v_old * dc + self.v_new * (1 - dc), 0, self.size - 1e-6)
        self._spend_flight_energy(dc)

    def _spend_flight_energy(self, dc):
        # take the flight energy for this second out of each flying drone's battery
        for i in range(self.S["n_drones"]):
            if self.on[i]:
                E = (flight_power(self.S, np.linalg.norm(self.v_old[i])) * dc +
                     flight_power(self.S, np.linalg.norm(self.v_new[i])) * (1 - dc))
                self.batt[i] -= E

    def pos_at(self, node, tau):
        # get the true position of a drone (or the ground station) at time tau in this second
        if node >= self.S["n_drones"]:
            return self.gs
        dt = min(max(tau - self.t0, 0.0), 1.0)
        dc = self.S["d_comp"]
        p0, vo, vn = self.p0[node], self.v_old[node], self.v_new[node]
        if dt <= dc:
            x, y = p0[0] + vo[0] * dt, p0[1] + vo[1] * dt
        else:
            x = p0[0] + vo[0] * dc + vn[0] * (dt - dc)
            y = p0[1] + vo[1] * dc + vn[1] * (dt - dc)
        hi_x, hi_y = self.size - 1e-6
        return np.array((min(max(x, 0.0), hi_x), min(max(y, 0.0), hi_y)))

    def vel_at(self, node, tau):
        # get the velocity in use at time tau: old command before d_comp, new command after
        return self.v_old[node] if tau - self.t0 <= self.S["d_comp"] else self.v_new[node]

    def take_frame(self, i, t_epoch, tau):
        # take one camera frame for drone i: which cells it sees and the YOLO result for each
        seen = cells_seen(self.S, self.pos_at(i, tau))
        key = (i, int(t_epoch))
        if self.replay is not None:
            seen_r, z = self.replay[key]
            assert np.array_equal(seen_r, seen), "replay only works if the drone is in the same place"
        else:
            k = self.looks[seen] % self.u_hit.shape[1]
            hit = self.u_hit[seen, k] < self.S["p_detect"]
            fa = self.u_fa[seen, k] < self.S["p_false"]
            z = np.where(self.humans[seen], hit, fa)
        self.looks[seen] += 1
        self.cam_log[key] = (seen.copy(), np.array(z, bool))
        return seen, z

    def spend(self, node, joules):
        # take radio energy out of a drone's battery (the ground station has no battery)
        if node < self.S["n_drones"]:
            self.batt[node] -= joules

    def check_reserve(self):
        # land every drone that has reached its battery reserve
        landed = self.on & (self.batt <= self.S["reserve"] * self.S["battery_J"])
        self.on &= ~landed
        return np.flatnonzero(landed)
