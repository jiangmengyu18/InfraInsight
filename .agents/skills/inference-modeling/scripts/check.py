"""Offline checks for latency comparisons and two-point communication fits."""
import argparse
import json
import math


def positive(value):
    x = float(value)
    if not math.isfinite(x) or x <= 0:
        raise argparse.ArgumentTypeError("Expected a finite positive value")
    return x


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    compare = commands.add_parser("compare")
    for key in ("predicted_ms", "actual_ms"):
        compare.add_argument(key, type=positive)
    fit = commands.add_parser("fit")
    for key in ("small_bytes", "small_us", "large_bytes", "large_us"):
        fit.add_argument(key, type=positive)
    a = parser.parse_args()
    if a.command == "compare":
        gap = a.actual_ms - a.predicted_ms
        result = dict(gap_ms=gap, attainment_pct=100 * a.predicted_ms / a.actual_ms,
                      signed_error_pct=-100 * gap / a.actual_ms)
    else:
        if a.large_bytes <= a.small_bytes or a.large_us <= a.small_us:
            parser.error("Sizes and times must both increase")
        slope = (a.large_us - a.small_us) / (a.large_bytes - a.small_bytes)
        alpha = a.small_us - slope * a.small_bytes
        result = dict(alpha_us=alpha, bandwidth_GB_s=0.001 / slope)
        if alpha < 0:
            result["warning"] = "Negative intercept. Check algorithm and measurement range."
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
