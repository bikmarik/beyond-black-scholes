"""Extract reproducible exchange inputs (OpenAI Codex, Binance and Tardis schemas)."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

BINANCE = "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1h"
DERIBIT = (
    "https://datasets.tardis.dev/v1/deribit/options_chain/2023/12/01/OPTIONS.csv.gz"
)
MONTHS = tuple(
    f"{year}-{month:02d}"
    for year, start in ((2023, 7), (2024, 1))
    for month in range(start, start + 6)
)
CUTOFF_US = 1_701_388_860_000_000
OPTION_COLUMNS = (
    "symbol",
    "local_timestamp",
    "timestamp",
    "type",
    "strike_price",
    "expiration",
    "bid_price",
    "ask_price",
    "underlying_price",
    "underlying_index",
)


def extract_spot(output: Path, archives: Path | None) -> list[str]:
    """Write observed spot candle fields and return their monthly public URLs."""
    urls = []
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("open_time_ms", "open", "close", "volume_btc"))
        for month in MONTHS:
            url = f"{BINANCE}/BTCUSDT-1h-{month}.zip"
            urls.append(url)
            archive: Path | io.BytesIO
            if archives is None:
                with urlopen(url, timeout=30) as response:
                    archive = io.BytesIO(response.read())
            else:
                archive = archives / f"{month}.zip"
            with ZipFile(archive) as zipped:
                with zipped.open(f"BTCUSDT-1h-{month}.csv") as raw:
                    for row in csv.reader(io.TextIOWrapper(raw)):
                        writer.writerow([row[i] for i in (0, 1, 4, 5)])
    return urls


def extract_options(output: Path, archive: Path | None) -> None:
    """Write the last received BTC option record per instrument at the cutoff."""
    latest: dict[str, dict[str, str]] = {}
    with (
        urlopen(DERIBIT, timeout=30) if archive is None else archive.open("rb")
    ) as source:
        with gzip.GzipFile(fileobj=source) as raw:
            for row in csv.DictReader(io.TextIOWrapper(raw)):
                local_timestamp = int(row["local_timestamp"])
                if local_timestamp > CUTOFF_US:
                    break
                symbol = row["symbol"]
                if symbol.startswith("BTC-") and row["type"] in ("put", "call"):
                    latest[symbol] = row
            else:
                raise ValueError(
                    "The Deribit archive ended before the snapshot cutoff."
                )
    if not latest:
        raise ValueError(
            "The Deribit archive contained no BTC option records before cutoff."
        )
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, OPTION_COLUMNS, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(latest[symbol] for symbol in sorted(latest))


def main() -> None:
    """Extract both datasets and record the source URLs and output hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--spot-archives", type=Path)
    parser.add_argument("--options-archive", type=Path)
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    spot = args.data / "btc_spot_hourly.csv"
    options = args.data / "deribit_btc_snapshot.csv"
    urls = extract_spot(spot, args.spot_archives)
    extract_options(options, args.options_archive)
    sources = {
        spot.name: {
            "urls": urls,
            "sha256": hashlib.sha256(spot.read_bytes()).hexdigest(),
        },
        options.name: {
            "url": DERIBIT,
            "cutoff_us": CUTOFF_US,
            "sha256": hashlib.sha256(options.read_bytes()).hexdigest(),
        },
    }
    (args.data / "source_manifest.json").write_text(
        json.dumps(sources, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
