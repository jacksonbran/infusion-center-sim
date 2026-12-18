from dataclasses import dataclass
import numpy as np
import pandas as pd
import simpy


@dataclass
class ClinicConfig:
    n_chairs: int = 12
    n_nurses: int = 4          # 1:3 nurse-to-chair ratio
    n_pharmacists: int = 2
    n_patients: int = 28
    no_show_rate: float = 0.08
    open_minutes: int = 480    # 8:00 AM – 4:00 PM scheduling window (8 hrs)
    seed: int = 42


# Patient acuity mix: (label, probability, mean_infusion_min, std_infusion_min)
PATIENT_TYPES = [
    ("Short",  0.35, 45,  10),
    ("Medium", 0.40, 120, 20),
    ("Long",   0.25, 240, 30),
]


def generate_schedule(cfg: ClinicConfig, strategy: str, rng: np.random.Generator) -> pd.DataFrame:
    """Create a synthetic daily schedule under 'baseline' or 'staggered' rules."""
    labels = [p[0] for p in PATIENT_TYPES]
    probs = [p[1] for p in PATIENT_TYPES]
    chosen = rng.choice(labels, size=cfg.n_patients, p=probs)

    rows = []
    for label in chosen:
        if rng.random() < cfg.no_show_rate:
            continue
        _, _, mean_dur, std_dur = next(p for p in PATIENT_TYPES if p[0] == label)
        infusion_dur = max(20.0, rng.normal(mean_dur, std_dur))
        rows.append({"type": label, "infusion_min": infusion_dur})

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    if strategy == "baseline":
        # Long infusions tend to book early morning
        order = {"Long": 0, "Medium": 1, "Short": 2}
        df["sort_key"] = df["type"].map(order)
        df = df.sort_values("sort_key").drop(columns="sort_key").reset_index(drop=True)
    elif strategy == "staggered":
        # Spread long infusions across the morning; fill gaps with short/medium
        order = {"Short": 0, "Long": 1, "Medium": 2}
        df["sort_key"] = df["type"].map(order) + rng.uniform(0, 1.5, size=len(df))
        df = df.sort_values("sort_key").drop(columns="sort_key").reset_index(drop=True)

    # Space scheduled arrival times evenly across the first 5 hours (300 min)
    sched_times = np.linspace(0, min(300, cfg.open_minutes - 180), len(df))
    jitter = rng.normal(0, 8, size=len(df))  # Patients arrive early/late
    df["sched_time"] = sched_times
    df["arrival_time"] = np.clip(sched_times + jitter, 0, None)
    return df.sort_values("arrival_time").reset_index(drop=True)


def patient_journey(
    env: simpy.Environment,
    row: dict,
    chairs: simpy.Resource,
    nurses: simpy.Resource,
    pharmacy: simpy.Resource,
    rng: np.random.Generator,
    logs: list,
):
    # Wait until patient physically arrives
    yield env.timeout(row["arrival_time"])
    t_arr = env.now

    # 1. Request an infusion chair
    with chairs.request() as chair_req:
        yield chair_req
        t_chair = env.now

        # 2. Pharmacy prepares individualized drug (lognormal right-skew)
        with pharmacy.request() as pharm_req:
            yield pharm_req
            prep_time = rng.lognormal(mean=np.log(18), sigma=0.35)
            yield env.timeout(prep_time)

        # 3. Nurse starts IV / checks vitals (15 min)
        with nurses.request() as nurse_req:
            yield nurse_req
            hookup_time = max(8.0, rng.normal(15, 3))
            yield env.timeout(hookup_time)

        t_start_infusion = env.now

        # 4. Infusion duration (chair occupied; nurse free for other tasks)
        yield env.timeout(row["infusion_min"])

        # 5. Nurse disconnects & completes discharge (10 min) + chair turnover (10 min)
        with nurses.request() as nurse_req:
            yield nurse_req
            yield env.timeout(10.0)

        t_depart = env.now
        yield env.timeout(10.0)  # Cleaning / turnover before next patient

    logs.append({
        "type": row["type"],
        "arrival_min": t_arr,
        "wait_for_chair_min": t_chair - t_arr,
        "total_wait_before_infusion_min": t_start_infusion - t_arr,
        "infusion_min": row["infusion_min"],
        "departure_min": t_depart,
    })


def run_replication(cfg: ClinicConfig, strategy: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    chairs = simpy.Resource(env, capacity=cfg.n_chairs)
    nurses = simpy.Resource(env, capacity=cfg.n_nurses)
    pharmacy = simpy.Resource(env, capacity=cfg.n_pharmacists)

    schedule = generate_schedule(cfg, strategy, rng)
    logs = []

    for _, row in schedule.iterrows():
        env.process(patient_journey(env, row.to_dict(), chairs, nurses, pharmacy, rng, logs))

    env.run()
    res = pd.DataFrame(logs)

    finish_time = res["departure_min"].max()
    total_chair_min = (res["infusion_min"] + 45).sum()  # rough occupied time
    chair_util = min(1.0, total_chair_min / (cfg.n_chairs * max(cfg.open_minutes, finish_time)))

    return {
        "strategy": strategy,
        "patients_seen": len(res),
        "p50_wait_min": res["total_wait_before_infusion_min"].median(),
        "p90_wait_min": np.percentile(res["total_wait_before_infusion_min"], 90),
        "end_of_day_min": finish_time,
        "overtime_min": max(0.0, finish_time - cfg.open_minutes),
        "chair_util": chair_util,
    }


def run_experiment(cfg: ClinicConfig, n_reps: int = 50) -> pd.DataFrame:
    results = []
    for strategy in ["baseline", "staggered"]:
        for rep in range(n_reps):
            results.append(run_replication(cfg, strategy, seed=cfg.seed + rep))
    return pd.DataFrame(results)


if __name__ == "__main__":
    cfg = ClinicConfig()
    summary = run_experiment(cfg, n_reps=50)
    print(summary.groupby("strategy")[["p50_wait_min", "p90_wait_min", "overtime_min", "chair_util"]].mean().round(2))