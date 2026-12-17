"""Offline checks on the particle filter seed and availability of matched histories."""

from pathlib import Path
import csv
import numpy as np
import filters, variants
import bounded_cases as b

R = Path("results")


def read(name):
    with (R / name).open() as f:
        return list(csv.DictReader(f))


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def matched(rows, verbose=True):
    from score import write

    vals = {(r["id"], r["method"]): r for r in rows if int(r["horizon"]) == 0}
    methods = sorted(
        {m for k, m in vals if k.startswith("H") or k.startswith("B") and len(k) == 9}
        - {"Astra Hybrid"}
    )
    assert len(methods) == 17
    out = []
    for p, profile in [(0, "nominal"), (17, "mixed")]:

        def case(m, s):
            return f"B{m:02}-{p:02}-00" if s == 5 else f"H{m:02}-{p:02}-{s:02}"

        paths = [
            m
            for m in range(16)
            if all((case(m, s), "Astra Direct") in vals for s in variants.WINDOWS)
        ]
        if not paths:
            continue
        for s in variants.WINDOWS:
            for method in methods:
                rr = [vals[case(m, s), method] for m in paths]
                assert all(r["profile"] == profile for r in rr)
                out.append(
                    dict(
                        profile=profile,
                        n=len(paths),
                        path_ids=" ".join(f"{m:02}" for m in paths),
                        seconds=s,
                        method=method,
                        position_rmse_m=rms([float(r["pos_error_m"]) for r in rr]),
                        velocity_rmse_mps=rms([float(r["vel_error_mps"]) for r in rr]),
                    )
                )
    write("history_matched.csv", out)
    for row in out:
        if verbose and row["method"] == "Astra Direct":
            print(row, flush=True)
    return out


def pf_sensitivity(rows):
    # Preserve historical PF output as the primary result. Only the PF uses this seed in run_filters.
    from score import write

    original = {r["id"]: r for r in rows if r["method"] == "PF"}

    def all_cases():
        for ms in b.panel():
            yield b.make(*ms)
        for group in ("ablation", "history"):
            for c, _, _ in variants.extra(group):
                yield c

    check = []
    for c in all_cases():
        first = next(i for i, r in enumerate(c.rows) if r[1] is not None)
        seed = int(np.random.SeedSequence([c.seed, 0x5046]).generate_state(1)[0])
        assert seed != c.seed
        new = filters.run_filters(c.rows[first:], c.sr, c.sa, seed=seed)["PF"][-1]
        delta = new - c.truth[-1]
        prev = original[c.id]
        check.append(
            dict(
                id=c.id,
                profile=prev["profile"],
                sensor_seed=c.seed,
                pf_seed=seed,
                old_position_m=float(prev["pos_error_m"]),
                old_velocity_mps=float(prev["vel_error_mps"]),
                new_position_m=float(np.linalg.norm(delta[:2])),
                new_velocity_mps=float(np.linalg.norm(delta[2:])),
            )
        )
    assert len(check) == len(original) == 208
    write("pf_seed.csv", check)
    metrics = read("summary.csv")
    out = []
    for row in read("repeat_rounds.csv"):
        profile = row["profile"]
        panel = [
            r
            for r in check
            if r["id"].startswith("B") and profile in (r["profile"], "all")
        ]
        assert len(panel) == int(row["n"])
        estimates = [
            r
            for r in metrics
            if r["study"] == "repeat"
            and r["condition"] == row["round"]
            and r["profile"] == profile
        ]
        assert len(estimates) == 18
        for metric, field in [("position", "position_m"), ("velocity", "velocity_mps")]:
            score = lambda name: float(
                next(r[metric] for r in estimates if r["method"] == name)
            )
            astra = score("Astra Direct")
            old = rms([r["old_" + field] for r in panel])
            new = rms([r["new_" + field] for r in panel])
            assert abs(old - score("PF")) < 1e-8
            base = 1 + sum(
                float(r[metric]) < astra for r in estimates if r["method"] != "PF"
            )
            assert base + int(old < astra) == int(row[metric + "_rank"])
            out.append(
                dict(
                    profile=profile,
                    round=row["round"],
                    metric=metric,
                    pf_original_rmse=old,
                    pf_reseeded_rmse=new,
                    astra_original_rank=base + int(old < astra),
                    astra_reseeded_rank=base + int(new < astra),
                )
            )
    write("pf_ranks.csv", out)
    print(
        "Astra rank changes",
        sum(t["astra_original_rank"] != t["astra_reseeded_rank"] for t in out),
        "of",
        len(out),
    )


if __name__ == "__main__":
    obs = read("observations.csv")
    matched(obs)
    pf_sensitivity(obs)
