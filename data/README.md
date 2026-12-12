# BTC calibration inputs

- `btc_spot_hourly.csv` contains UTC interval-start time, open, close and traded base volume from the [Binance public-data archive](https://github.com/binance/binance-public-data/tree/master) for hourly BTCUSDT spot candles, July 2023 through June 2024. The split is 1 January 2024 UTC.
- `deribit_btc_snapshot.csv` contains observed BTC inverse option quotes from the [Tardis public first-day Deribit option chain](https://docs.tardis.dev/historical-data-details/deribit), 1 December 2023. It retains the latest option record on or before 00:01 UTC per instrument, ranked by local receipt time. The raw archive is much larger and the extractor reads only its relevant prefix. The scenario instrument is a linear USD option. For calibration, BTC premiums are converted at the contemporaneous Binance BTCUSDT opening price (USDT at par) and normalized by the exchange-provided forward. The fit applies the predetermined quote filters in the protocol.
- `source_manifest.json` records source URLs and fingerprints of the included extracts. The data are preserved as research inputs. `src.acquire` recreates them from either the archives in a local directory or public URLs.

All hour boundaries and year fractions use a 24/7 UTC calendar. The holdout is reserved for validation of return properties.
