#!/usr/bin/env python3
"""
A tool to capture some of the high-level gem5 stats to fit a screen.
"""

import sys
import re
import argparse
from pathlib import Path


class Gem5StatsCollector:

    def __init__(self, stats_file="m5out/stats.txt"):
        self.stats_file = Path(stats_file)

    def check_stats_file(self):
        """Check if gem5 stats file exists"""
        if not self.stats_file.exists():
            print(
                f"No gem5 statistics found ({self.stats_file} missing)",
                file=sys.stderr,
            )
            return False
        return True

    def extract_stat_value(self, pattern, default="N/A"):
        """Extract a single statistic value from stats file"""
        try:
            with open(self.stats_file, "r") as f:
                for line in f:
                    if re.search(pattern, line):
                        parts = line.split()
                        if len(parts) >= 2:
                            return parts[1]
        except Exception as e:
            print(f"Warning: Error reading stats file: {e}", file=sys.stderr)
        return default

    def extract_stats_matching(self, patterns):
        """Extract statistics matching any of the given patterns"""
        results = []
        try:
            with open(self.stats_file, "r") as f:
                for line in f:
                    for pattern in patterns:
                        if re.search(pattern, line):
                            results.append(line.strip())
                            break
        except Exception as e:
            print(f"Warning: Error reading stats file: {e}", file=sys.stderr)
        return results

    def collect_stats(self, output_file=None):
        """Collect specific gem5 statistics"""
        if not self.check_stats_file():
            return False

        # Define the specific metrics to collect with their patterns
        core_metrics = [
            ("numCycles", r"board\.processor\.cores\.core\.numCycles"),
            ("issueRate", r"board\.processor\.cores\.core\.issueRate"),
            ("fuBusy", r"board\.processor\.cores\.core\.fuBusy"),
            ("core.ipc", r"board\.processor\.cores\.core\.ipc"),
            ("core.idleCycles", r"board\.processor\.cores\.core\.idleCycles"),
            (
                "core.branchPred.mispredicted_0::total",
                r"board\.processor\.cores\.core\.branchPred\.mispredicted_0::total",
            ),
            (
                "core.commit.functionCalls",
                r"board\.processor\.cores\.core\.commit\.functionCalls",
            ),
            (
                "core.decode.idleCycles",
                r"board\.processor\.cores\.core\.decode\.idleCycles",
            ),
            (
                "core.fetch.cacheLines",
                r"board\.processor\.cores\.core\.fetch\.cacheLines",
            ),
            ("core.iew.idleCycles",
             r"board\.processor\.cores\.core\.iew\.idleCycles"),
            (
                "core.rename.blockCycles",
                r"board\.processor\.cores\.core\.rename\.blockCycles",
            ),
            (
                "core.rename.idleCycles",
                r"board\.processor\.cores\.core\.rename\.idleCycles",
            ),
            (
                "core.rename.serializeStallCycles",
                r"board\.processor\.cores\.core\.rename\.serializeStallCycles",
            ),
            ("iew.iqFullEvents",
             r"board\.processor\.cores\.core\.iew\.iqFullEvents"),
            ("iew.lsqFullEvents",
             r"board\.processor\.cores\.core\.iew\.lsqFullEvents"),
            (
                "iew.branchMispredicts",
                r"board\.processor\.cores\.core\.iew\.branchMispredicts",
            ),
            (
                "core.commit.commitNonSpecStalls",
                r"board\.processor\.cores\.core\.commit\.commitNonSpecStalls",
            ),
            (
                "core.fetchStats0.icacheStallCycles",
                r"board\.processor\.cores\.core\.fetchStats0\.icacheStallCycles",
            ),
        ]

        # Cache statistics patterns
        cache_patterns = [
            r"cache_hierarchy.*overallHits::total",
            r"cache_hierarchy.*overallMisses::total",
            r"cache_hierarchy.*overallAccesses::total",
        ]

        if output_file:
            output = open(output_file, "w")
        else:
            output = sys.stdout

        try:
            output.write("=== gem5 Performance Statistics ===\n\n")

            # Collect core metrics
            output.write("Core Performance Metrics:\n")
            for metric_name, pattern in core_metrics:
                value = self.extract_stat_value(pattern)
                output.write(f"  {metric_name}: {value}\n")

            output.write("\nCache Statistics:\n")
            cache_stats = self.extract_stats_matching(cache_patterns)
            if cache_stats:
                for stat in cache_stats:
                    # Clean up the stat line for better readability
                    parts = stat.split()
                    if len(parts) >= 2:
                        stat_name = parts[0].replace("board.cache_hierarchy.",
                                                     "")
                        stat_value = parts[1]
                        output.write(f"  {stat_name}: {stat_value}\n")
            else:
                output.write("  No cache statistics found\n")

            # Additional simulation overview
            output.write("\nSimulation Overview:\n")
            overview_metrics = [
                ("simTicks", r"^simTicks"),
                ("simSeconds", r"^simSeconds"),
                ("simInsts", r"^simInsts"),
                ("simOps", r"^simOps"),
            ]

            for name, pattern in overview_metrics:
                value = self.extract_stat_value(pattern)
                output.write(f"  {name}: {value}\n")

            if output_file:
                print(f"Statistics collected to {output_file}")

            return True

        except Exception as e:
            print(f"Error collecting statistics: {e}", file=sys.stderr)
            return False
        finally:
            if output_file and output != sys.stdout:
                output.close()


def main():
    parser = argparse.ArgumentParser(
        description="Collect gem5 simulation statistics")
    parser.add_argument(
        "--stats-file",
        default="m5out/stats.txt",
        help="Path to gem5 stats.txt file (default: m5out/stats.txt)",
    )
    parser.add_argument("--output", "-o", help="Output file (default: stdout)")

    args = parser.parse_args()

    collector = Gem5StatsCollector(args.stats_file)
    success = collector.collect_stats(args.output)

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
