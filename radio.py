import math

default_phy = dict(
    P_t_dBm=15.0,
    PL_1m_dB=40.05,
    n_path=2.0,
    sigma_dB=4.0,
    noise_dBm=-91.0,
    cs_dBm=-82.0,
    margin_dB=5.0,
    P_radio_W=1.0,
)

mcs_rate_mbps = [6.5, 13.0, 19.5, 26.0, 39.0, 52.0, 58.5, 65.0]
mcs_sens_dbm = [-82.0, -79.0, -77.0, -74.0, -70.0, -66.0, -65.0, -64.0]
mcs_ndbps = [26, 52, 78, 104, 156, 208, 234, 260]

slot = 9e-6
sifs = 10e-6
difs = sifs + 2 * slot
cw_min = 15
cw_max = 1023
retry_limit = 7
ht_preamble = 36e-6
signal_ext = 6e-6
ack_time = 44e-6
overhead_bytes = 28 + 8 + 20 + 8


def rx_power_dBm(d, phy=default_phy):
    # get the received power at distance d with log-distance path loss
    d = max(float(d), 1.0)
    return phy["P_t_dBm"] - phy["PL_1m_dB"] - 10.0 * phy["n_path"] * math.log10(d)


def snr_min_dB(mcs, phy=default_phy):
    # get the lowest SNR that decodes a frame at this MCS
    return mcs_sens_dbm[mcs] - phy["noise_dBm"]


def pick_mcs(d_est, phy=default_phy):
    # pick the fastest MCS whose sensitivity is met with a safety margin
    p = rx_power_dBm(d_est, phy) - phy["margin_dB"]
    best = 0
    for m, s in enumerate(mcs_sens_dbm):
        if p >= s:
            best = m
    return best


def frame_bytes(payload_bits):
    # get the frame length on air: payload plus MAC, IP and UDP overhead
    return math.ceil(payload_bits / 8) + overhead_bytes


def airtime(payload_bits, mcs):
    # get the time on air of one 802.11n frame
    L = frame_bytes(payload_bits)
    n_sym = math.ceil((16 + 8 * L + 6) / mcs_ndbps[mcs])
    return ht_preamble + 4e-6 * n_sym + signal_ext


def p_arrive(d, mcs, phy=default_phy):
    # get the chance a frame arrives, with log-normal fading around the mean power
    z = (rx_power_dBm(d, phy) - mcs_sens_dbm[mcs]) / phy["sigma_dB"] if phy["sigma_dB"] > 0 else math.inf
    if z == math.inf:
        return 1.0 if rx_power_dBm(d, phy) >= mcs_sens_dbm[mcs] else 0.0
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def tx_energy(payload_bits, mcs, phy=default_phy):
    # get the radio energy to send one frame
    return phy["P_radio_W"] * airtime(payload_bits, mcs)


def dbm_to_mw(x):
    # convert dBm to mW
    return 10.0 ** (x / 10.0)


if __name__ == "__main__":
    print("distance  P_r[dBm]  MCS  rate[Mbps]  p_arrive(MCS)")
    for d in (50, 100, 200, 300, 400, 500, 566, 700, 800):
        m = pick_mcs(d)
        print(f"{d:6d} m  {rx_power_dBm(d):7.1f}  {m:3d}  {mcs_rate_mbps[m]:8.1f}  {p_arrive(d, m):.3f}")
    bits = 96 + 30 * 12
    print(f"\n30-cell data message = {bits} bits payload, {frame_bytes(bits)} bytes on air")
    for m in (0, 7):
        print(f"  MCS{m}: airtime {airtime(bits, m)*1e6:.0f} us, E_tx {tx_energy(bits, m)*1e3:.3f} mJ")
