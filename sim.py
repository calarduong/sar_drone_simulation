import math
import numpy as np

from common import default_settings, voronoi, shared_border, energy_per_cell, grid_shape
from world import World
from drone import Drone
from channel import Channel, Frame
from radio import sifs, default_phy


def run_mission(S, keep_curve=False, replay=None, humans_override=None, keep_logs=False):
    # run one mission second by second and keep score
    Frame._next_id = 0
    S = dict(S)
    N, T = S["n_drones"], S["T"]
    world = World(S, replay=replay, humans_override=humans_override)
    gs_id = N
    drones = [Drone(i, S, world.prior, world.centers, world.launch_pos, world.launch_batt, gs_id)
              for i in range(N)]

    gs_first = {}
    gs_check = {}

    def rx(node, frame, t_arr):
        # deliver a frame: the ground station verifies detections, drones queue everything else
        if node == gs_id:
            if frame.kind == "det":
                for c in frame.payload["cells"]:
                    c = int(c)
                    if c in gs_first:
                        continue
                    gs_first[c] = (t_arr, frame.payload["t_conf"][c])
                    if S["gs_verify"]:
                        p = S["gs_recall"] if world.humans[c] else S["gs_false"]
                        gs_check[c] = (t_arr + S["d_gs"], bool(world.rng_gs.random() < p))
                    else:
                        gs_check[c] = (t_arr, True)
            return []
        return drones[node].radio_receive(frame, t_arr)

    def mac_result(node, frame, ok, t):
        # pass a MAC result back to the drone that sent the frame
        if node < N:
            drones[node].mac_result(frame, ok, t)

    phy = dict(default_phy, n_path=S["n_path"], sigma_dB=S["sigma_dB"])
    chan = Channel(N + 1, world.rng_chan, world.pos_at,
                   lambda n: True if n == gs_id else bool(world.on[n]),
                   rx, mac_result, world.spend, phy)

    E_cell = energy_per_cell(S)
    coverage = np.zeros(T)
    J_sum = dict(duplicate=0.0, collision=0.0, belief=0.0, detect=0.0, aoi=0.0)
    rec = dict(looks=0, wasted=0, data_tx=0, data_intended=0)
    grid_x, grid_y = grid_shape(S)

    T_run = T
    for t in range(T):
        # each drone decides its velocity and messages from what it knows
        v_old = np.zeros((N, 2)); v_new = np.zeros((N, 2))
        out = []
        for i in range(N):
            if not world.on[i]:
                continue
            vo, vn, frames, W = drones[i].step(float(t), world.pos[i].copy(), float(world.batt[i]))
            v_old[i], v_new[i] = vo, vn
            out += frames

        # centralized baseline: send data frames in value order with no contention
        if S["policy"] == "centralized":
            data = sorted([f for f in out if f.kind == "data"], key=lambda f: -f.W)
            cursor = t + S["d_comp"]
            for f in data:
                f.scheduled = True
                f.t_ready = cursor
                cursor += f.air + sifs
        for f in out:
            if f.kind == "data":
                rec["data_tx"] += 1
                rec["data_intended"] += int(world.on.sum()) - 1
            chan.submit(f)

        # fly, then send position messages in their reserved slots and run the channel
        world.move(float(t), v_old, v_new)
        for i in range(N):
            if not world.on[i]:
                continue
            for j in range(S["kin_rate"]):
                tau = t + (j + (i + 0.5) / N) / S["kin_rate"]
                f = Frame(i, "kin", [l for l in range(N) if l != i], False, S["kin_bits"],
                          0 if S["fixed_mcs"] is None else int(S["fixed_mcs"]),
                          dict(pos=world.pos_at(i, tau).copy(), vel=world.vel_at(i, tau).copy(), t=tau), tau)
                chan.reserve_kin(tau, f)
        chan.run(float(t), float(t + 1))

        # take camera frames; YOLO results reach each drone d_det later
        tau_cap = t + 1 - (S["d_det"] % 1.0)
        for i in range(N):
            if not world.on[i]:
                continue
            seen, z = world.take_frame(i, t, tau_cap)
            drones[i].camera(t + 1 + math.floor(S["d_det"]), seen, z)
            others = np.zeros(seen.size, bool)
            for l in range(N):
                if l != i:
                    others |= drones[l].own_res[seen]
            rec["looks"] += seen.size
            rec["wasted"] += int((others & ~drones[i].known[seen]).sum())
        world.check_reserve()
        if S["policy"] == "oracle":
            allres = np.any([dr.own_res for dr in drones], axis=0)
            for dr in drones:
                dr.known |= allres
                dr.est_pos[:] = world.pos; dr.est_vel[:] = world.v_new; dr.t_heard[:] = t + 1
                dr.est_batt[:] = world.batt

        # add up the coordination cost J(t) from the true state (for scoring only, drones never see it)
        true_owner = voronoi(world.centers, world.pos, world.batt, world.on)
        border = shared_border(true_owner, grid_x, grid_y, N)
        for i in range(N):
            for l in range(N):
                if i == l or not (world.on[i] and world.on[l]):
                    continue
                dl = drones[l]
                guess = dl.est_pos[i] + dl.est_vel[i] * (t - dl.t_heard[i])
                D = float(np.linalg.norm(world.pos[i] - guess))
                strip = (true_owner == i) & ~drones[i].known
                rho = drones[i].belief[strip].mean() if strip.any() else 0.0
                J_sum["duplicate"] += rho * border[i, l] * 0.5 * D / S["cell"]
                d = float(np.linalg.norm(world.pos[i] - world.pos[l]))
                vi, vl = world.v_new[i], world.v_new[l]
                closing = np.dot(vi - vl, world.pos[l] - world.pos[i]) > 0
                J_sum["collision"] += S["kappa"] * closing * D / max(d - S["d_safe"], 1.0)
                J_sum["belief"] += S["rho_b"] * int((drones[i].own_res & ~dl.known).sum())
                J_sum["aoi"] += S["rho_aoi"] * (t - dl.t_data[i])
        for dr in drones:
            for c, (t0, conf) in dr.pending.items():
                if c not in gs_first:
                    J_sum["detect"] += S["eps_det"] * conf * (t - t0)
        # Cover(t): fraction of cells resolved by any drone (Eq. 3)
        coverage[t] = np.any([dr.own_res for dr in drones], axis=0).mean()
        if S.get("stop_when_done") and coverage[t] >= 1.0 and t >= S["T_cover"] and \
                not any(dr.pending or dr.in_flight for dr in drones):
            coverage[t:] = 1.0
            T_run = t + 1
            break

    # finish frames still on air, then collect the results
    chan.run(float(T_run), float(T_run) + 0.1)
    J_avg = {k: v / T_run for k, v in J_sum.items()}
    J_mean = sum(J_avg.values())
    log = chan.log
    E_radio = sum(x["f"].air for x in log) * 1.0
    data_tx = [x for x in log if x["f"].kind == "data"]
    delivered = sum(len(x.get("delivered", [])) for x in data_tx)
    lat = [x["e"] - x["f"].t_created for x in data_tx if x.get("delivered")]
    ss = sorted(log, key=lambda x: x["s"])
    collided = 0
    for a, x in enumerate(ss):
        for y in ss[a + 1:a + 20]:
            if y["s"] >= x["e"]:
                break
            if y["src"] != x["src"]:
                collided += 1
                break
    confirmed = [c for c, (tv, ok) in gs_check.items() if ok]
    true_found = [c for c in confirmed if world.humans[c]]
    false_rep = [c for c in confirmed if not world.humans[c]]
    onboard_false = [c for c in gs_first if not world.humans[c]]
    gs_missed = [c for c, (tv, ok) in gs_check.items() if not ok and world.humans[c]]
    delay = [gs_check[c][0] - gs_first[c][1] for c in true_found]
    n_h = int(world.humans.sum())
    t_people = max(gs_check[c][0] for c in true_found) if len(true_found) == n_h else float("nan")
    # time until 90% of the real people are verified (defined even if the ground station misses one)
    verify_times = sorted(gs_check[c][0] for c in true_found)
    k90 = math.ceil(0.9 * n_h)
    t_people90 = verify_times[k90 - 1] if len(verify_times) >= k90 else float("nan")
    hit90 = np.flatnonzero(coverage >= 0.9)
    hit100 = np.flatnonzero(coverage >= 1.0)
    res = dict(
        policy=S["policy"], payload=S["payload"], seed=S["seed"], N=N, lam=S["lam"], period=S["period"],
        planner=S["planner"],
        cover_T=float(coverage[min(S["T_cover"], T) - 1]),
        T_r=float(hit100[0] + 1) if hit100.size else float("nan"),
        t_people=t_people,
        t_people90=t_people90,
        onboard_false=len(onboard_false), gs_missed=len(gs_missed),
        drones_landed=int((~world.on).sum()),
        msgs_until_Tr=sum(1 for x in data_tx if x["s"] <= (hit100[0] + 1 if hit100.size else T)),
        coverage_end=float(coverage[-1]),
        t90=float(hit90[0]) if hit90.size else float(T),
        t100=float(hit100[0]) if hit100.size else float(T),
        found=len(true_found), false_reports=len(false_rep), humans=int(world.humans.sum()),
        report_delay=float(np.mean(delay)) if delay else float("nan"),
        J_mean=J_mean, J_parts=J_avg,
        energy_term=S["lam"] * E_radio / T, objective=J_mean + S["lam"] * E_radio / T,
        data_msgs=len(data_tx), appacks=sum(1 for x in log if x["f"].kind == "appack"),
        det_frames=sum(1 for x in log if x["f"].kind == "det"),
        delivery_ratio=delivered / max(rec["data_intended"], 1),
        latency_ms=1e3 * float(np.mean(lat)) if lat else float("nan"),
        latency_p95_ms=1e3 * float(np.percentile(lat, 95)) if lat else float("nan"),
        collided_frac=collided / max(len(log), 1),
        channel_busy=sum(x["f"].air for x in log) / T,
        E_radio_J=E_radio,
        kbits=sum(x["f"].bits for x in data_tx) / 1e3,
        wasted=rec["wasted"] / max(rec["looks"], 1),
        E_cell=E_cell,
    )
    if keep_curve:
        res["curve"] = coverage.tolist()
    if keep_logs:
        res["_drone_logs"] = [d.log for d in drones]
        res["_cam_log"] = world.cam_log
        res["_gs"] = gs_first
        res["_gs_check"] = gs_check
        res["_humans"] = world.humans.copy()
    return res


if __name__ == "__main__":
    import time
    t0 = time.time()
    r = run_mission(dict(default_settings))
    for k, v in r.items():
        print(f"{k:16s} {v}")
    print(f"took {time.time() - t0:.1f} s")
