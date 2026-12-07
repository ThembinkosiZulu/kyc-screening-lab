import random
import argparse
from pathlib import Path

from generator.config import load_config
from generator.clean import build_clean_dataset
from generator.sanctions import build_sanctions_list
from generator.collisions import fix_collisions
from generator.inject import Injector
from generator.chains import plant_chains
from generator.location_mismatch import plant_document_mismatches, plant_high_risk_locations
import pandas as pd
from generator.dob_noise import apply_dob_noise
from generator.harmless import add_harmless_holdings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None,
                        help="random seed (default: the one in config.yaml)")
    parser.add_argument("--out", default=".",
                        help="folder that receives data/ and answer_key/")
    args = parser.parse_args()

    cfg = load_config()
    if args.seed is not None:
        cfg["seed"] = args.seed
    seed = cfg["seed"]

    tables = build_clean_dataset(cfg, random.Random(f"{seed}-clean"))
    sanctions = build_sanctions_list(cfg, random.Random(f"{seed}-sanctions"))
    tables["persons"], n_fixed = fix_collisions(
        tables["persons"], sanctions, cfg, random.Random(f"{seed}-collisions"))
    print(f"people re-rolled to avoid the sanctions list: {n_fixed}")

    injector = Injector(tables, sanctions, cfg, random.Random(f"{seed}-inject"))
    injector.plant_sanctions_matches()
    injector.plant_lookalikes()
    plant_chains(injector, tables, cfg, random.Random(f"{seed}-chains"))
    plant_high_risk_locations(injector, tables, cfg, random.Random(f"{seed}-location"))
    plant_document_mismatches(injector, tables, cfg, random.Random(f"{seed}-mismatch"))
    add_harmless_holdings(injector, tables, cfg, random.Random(f"{seed}-harmless"))
    persons, answer_key = injector.results()
    persons, sanctions, answer_key = apply_dob_noise(
    persons, sanctions, answer_key, cfg, random.Random(f"{seed}-dob"))

    # the detector only gets the columns the spec asks for
    tables["persons"] = persons[["person_id", "full_name", "date_of_birth", "country"]]
    tables["sanctions_list"] = sanctions[["sanction_id", "full_name", "date_of_birth", "country"]]
    tables["high_risk_countries"] = pd.DataFrame({"country": cfg["high_risk_countries"]})

    out, key_dir = Path(args.out) / "data", Path(args.out) / "answer_key"
    out.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)

    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(df)} rows")

    answer_key.to_csv(key_dir / "answer_key.csv", index=False)
    print(f"answer_key: {len(answer_key)} rows")        


if __name__ == "__main__":
    main()