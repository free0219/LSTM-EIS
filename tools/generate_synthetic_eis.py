import csv
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "examples" / "synthetic_data"
SERIES = (("#1", 3, 1), ("#2", 4, 2), ("#3", 7, 2))
FREQUENCIES = tuple(10 ** (-2 + i * 0.4) for i in range(12))
DAYS = range(9)


def synthetic_row(sample_no: int, replicate_no: int, day: int, frequency: float) -> tuple[float, ...]:
    scale = 1.0 + 0.04 * day + 0.02 * sample_no + 0.01 * replicate_no
    resistance = 20.0 * scale
    capacitance = 0.002 / scale
    omega_c = 2.0 * math.pi * frequency * resistance * capacitance
    real = resistance / (1.0 + omega_c**2) + 2.0
    imag = -resistance * omega_c / (1.0 + omega_c**2)
    magnitude = math.hypot(real, imag)
    phase = math.degrees(math.atan2(imag, real))
    return math.log10(frequency), real, imag, magnitude, phase


def write_eis_csv(path: Path, sample_no: int, replicate_no: int, day: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        handle.write("Synthetic EIS data generated from an idealized RC model.\n")
        handle.write("No real experiment measurements are included.\n")
        writer = csv.writer(handle)
        writer.writerow(["Freq/Hz", "Z'/ohm", "Z''/ohm", "Z/ohm", "Phase/deg"])
        for frequency in FREQUENCIES:
            writer.writerow(synthetic_row(sample_no, replicate_no, day, frequency))


def main() -> None:
    for group_id, sample_no, replicate_no in SERIES:
        for day in DAYS:
            file_name = f"{sample_no}.{replicate_no}day{day}-eis.csv"
            write_eis_csv(OUTPUT_ROOT / group_id / file_name, sample_no, replicate_no, day)
    print(f"Generated deterministic synthetic EIS data under: {OUTPUT_ROOT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
